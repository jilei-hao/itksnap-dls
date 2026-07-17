import torch
import SimpleITK as sitk
import os
import time
import tempfile
import json
import numpy as np
import huggingface_hub as hf
from itksnap_dls.common.image_utils import SegmentServerConfig, global_config, config_hf_backend


class ModelWrapper:
    # Properties supported by this model
    ID: str = ""

    # Dimensionality of the model (2 or 3)
    DIMENSIONS: int = 0

    # Supported number of channels in the model (e.g., 1 or 3); list of integers, empty means any
    CHANNELS: list[int] = [1]

    # Supported interaction types
    INTERACTIONS: list[str] = []

    # Whether the model performs fully-automatic (prompt-free) segmentation via
    # run(). Interactive models leave this False and implement add_*_interaction().
    AUTOMATIC: bool = False

    def __init__(self):
        pass

    def run(self, options: dict | None = None):
        """Perform fully-automatic segmentation of the image set via set_image().

        Only meaningful for models with AUTOMATIC = True. `options` carries
        model-specific parameters (e.g. task, fast, roi_subset). Populates the
        result retrievable via get_result().
        """
        raise NotImplementedError(f"{self.ID} does not support automatic segmentation")


class nnInteractiveWrapper(ModelWrapper):
    # Huggingface properties
    HF_REPO_ID = "nnInteractive/nnInteractive"
    HF_MODEL_NAME = "nnInteractive_v1.0"

    # Model descriptor
    ID = "nnInteractive"
    DIMENSIONS = 3
    CHANNELS = [1]
    INTERACTIONS = ["point", "box", "scribble", "lasso"]

    def __init__(self, config: SegmentServerConfig = global_config):
        super().__init__()

        # Set the environment variables so that nnUnet does not complain
        os.environ['nnUNet_raw'] = '/nnUNet_raw'
        os.environ['nnUNet_preprocessed'] = '/nnUNet_preprocessed'
        os.environ['nnUNet_results'] = '/nnUNet_results'

        # Import nnInteractiveInferenceSession here to prevent slow startup
        from nnInteractive.inference.inference_session import nnInteractiveInferenceSession

        # Create an interactive session
        self.session = nnInteractiveInferenceSession(
            device=torch.device(config.device),
            use_torch_compile=False,
            verbose=False,
            torch_n_threads=config.n_cpu_threads,
            do_autozoom=True
        )

        config_hf_backend()

        # Download the model, optionally
        self.model_path = hf.snapshot_download(
            repo_id=self.HF_REPO_ID,
            allow_patterns=[f"{self.HF_MODEL_NAME}/*"],
            local_dir=config.hf_models_path)

        # Append the model name
        self.model_path = os.path.join(self.model_path, self.HF_MODEL_NAME)

        print(f'nnInteractive model available in {self.model_path}')

        # Load the model
        self.session.initialize_from_trained_model_folder(self.model_path)

    def set_image(self, sitk_image):
        self.input_image = sitk_image
        img = sitk.GetArrayFromImage(self.input_image)[None]  # Ensure shape (1, x, y, z)

        if img.ndim != 4:
            raise ValueError("Input image must be 4D with shape (1, x, y, z)")

        self.session.set_image(img)
        print(f'Image set of size {img.shape}')
        self.target_tensor = torch.zeros(img.shape[1:], dtype=torch.uint8)  # Must be 3D (x, y, z)
        self.session.set_target_buffer(self.target_tensor)

    def add_point_interaction(self, index_itk, include_interaction):
        self.session.add_point_interaction(tuple(index_itk[::-1]),
                                           include_interaction=include_interaction)

    def add_scribble_interaction(self, sitk_image, include_interaction):
        img = sitk.GetArrayFromImage(sitk_image)
        self.session.add_scribble_interaction(img, include_interaction=include_interaction)

    def add_lasso_interaction(self, sitk_image, include_interaction):
        img = sitk.GetArrayFromImage(sitk_image)
        self.session.add_lasso_interaction(img, include_interaction=include_interaction)

    def reset_interactions(self):
        self.target_tensor = torch.zeros(self.target_tensor.shape, dtype=torch.uint8)
        self.session.set_target_buffer(self.target_tensor)
        self.session.reset_interactions()

    def get_result(self):
        result = sitk.GetImageFromArray(self.target_tensor)
        result.CopyInformation(self.input_image)
        return result


class SAM2Wrapper(ModelWrapper):
    # Huggingface properties
    HF_REPO_ID = "facebook/sam2.1-hiera-large"

    # Model descriptor
    DIMENSIONS = 2
    CHANNELS = [1, 3]
    INTERACTIONS = ["point"]
    ID = "SAM2"

    def __init__(self, config: SegmentServerConfig = global_config):
        super().__init__()
        self.config = config

        config_hf_backend()

        # Lazy import to avoid requiring transformers at server startup
        from transformers import Sam2Processor, Sam2Model

        lfo = not config.https_enabled
        self.model = Sam2Model.from_pretrained(self.HF_REPO_ID, local_files_only=lfo).to(self.config.device)
        self.processor = Sam2Processor.from_pretrained(self.HF_REPO_ID, local_files_only=lfo)

    def set_image(self, sitk_image: sitk.Image):
        self.image_itk = sitk_image

        if sitk_image.GetNumberOfComponentsPerPixel() == 3:
            self.image_arr = sitk.GetArrayFromImage(sitk_image)[None, :, :, :]
        elif sitk_image.GetNumberOfComponentsPerPixel() == 1:
            self.image_arr = sitk.GetArrayFromImage(sitk_image)[None, :, :, None]
        else:
            raise ValueError("Input image must have 1 or 3 components per pixel")

        self.mask_pt = None
        self.image_embeddings_pt = None
        self.image_sizes = None
        self.all_points = None
        self.all_labels = None

    def add_point_interaction(self, index_itk: list[int], include_interaction: bool):
        input_points = torch.tensor([[[[index_itk[0], index_itk[1]]]]], dtype=torch.float32)
        input_labels = torch.tensor([[[1 if include_interaction else 0]]])

        self.all_points = input_points if self.all_points is None else torch.cat([self.all_points, input_points], dim=-2)
        self.all_labels = input_labels if self.all_labels is None else torch.cat([self.all_labels, input_labels], dim=-1)

        print(f'Interactions {self.all_points.detach().cpu().numpy().squeeze()} with labels {self.all_labels.detach().cpu().numpy().squeeze()}')
        inputs = self.processor(
            images=self.image_arr if self.image_embeddings_pt is None else None,
            original_sizes=self.image_sizes if self.image_embeddings_pt is not None else None,
            input_points=self.all_points,
            input_labels=self.all_labels,
            return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model(**inputs,
                                 multimask_output=False,
                                 image_embeddings=self.image_embeddings_pt)

        # DEBUG: store the mask in raw form
        sitk.WriteImage(sitk.GetImageFromArray(outputs.pred_masks.squeeze().detach().cpu().numpy()), '/tmp/masksam.nii.gz')
        with open('/tmp/sam_inputs.json', 'wt') as f:
            json.dump({'points': self.all_points.detach().cpu().numpy().tolist(),
                       'labels': self.all_labels.detach().cpu().numpy().tolist()}, f, indent=2)

        self.image_embeddings_pt = outputs.image_embeddings
        self.image_sizes = inputs["original_sizes"]

        m = self.processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"])
        self.mask_arr = np.array(m[0][0, 0, :, :])

    def reset_interactions(self):
        self.mask_pt = None
        self.all_points = None
        self.all_labels = None

    def get_result(self) -> sitk.Image:
        mask_itk = sitk.GetImageFromArray(self.mask_arr.astype(np.uint8))
        mask_itk.CopyInformation(self.image_itk)
        return mask_itk


class TotalSegmentatorWrapper(ModelWrapper):
    """Fully-automatic whole-body segmentation via TotalSegmentator (nnU-Net based).

    Unlike the interactive wrappers (nnInteractive, SAM2), this model takes no
    prompts: set_image() then run() produces a MULTI-LABEL segmentation whose
    label ids follow TotalSegmentator's class_map for the chosen task.

    License note: the default 'total' (CT) and 'total_mr' (MR) tasks ship
    Apache-2.0 weights (commercial redistribution OK). Several TotalSegmentator
    subtasks (e.g. tissue_types, coronary_arteries, brain_structures) carry
    non-commercial weights -- do not expose those without checking the license.
    """

    # Model descriptor
    ID = "TotalSegmentator"
    DIMENSIONS = 3
    CHANNELS = [1]
    INTERACTIONS = []          # no interactive prompts
    AUTOMATIC = True

    # Default task; Apache-2.0 weights. Use "total_mr" for MRI.
    DEFAULT_TASK = "total"

    def __init__(self, config: SegmentServerConfig = global_config):
        super().__init__()
        self.config = config
        self.input_image = None
        self.result_image = None

        # TotalSegmentator uses "gpu"/"cpu"/"mps"; map our "cuda"/"cpu"/"mps".
        self.ts_device = {"cuda": "gpu"}.get(config.device, config.device)

        # Weights auto-download to ~/.totalsegmentator on first run(); nothing to
        # load eagerly. The totalsegmentator package is imported lazily in run()
        # so the server does not require it unless this model is actually used.

    def set_image(self, sitk_image: sitk.Image):
        self.input_image = sitk_image
        self.result_image = None

    def run(self, options: dict | None = None) -> sitk.Image:
        if self.input_image is None:
            raise RuntimeError("set_image() must be called before run()")

        options = options or {}
        task = options.get("task", self.DEFAULT_TASK)
        fast = bool(options.get("fast", True))      # 3mm; snappy for demos
        roi_subset = options.get("roi_subset")      # optional list[str]

        # Lazy import: only require TotalSegmentator when actually running it.
        from totalsegmentator.python_api import totalsegmentator

        # Round-trip through NIfTI temp files: TotalSegmentator reads/writes NIfTI
        # and preserves image geometry, avoiding fragile in-memory
        # SimpleITK<->nibabel affine conversion. With ml=True the output is a
        # single multi-label image.
        with tempfile.TemporaryDirectory(prefix="totalseg_") as tmp:
            in_path = os.path.join(tmp, "input.nii.gz")
            out_path = os.path.join(tmp, "segmentation.nii.gz")
            sitk.WriteImage(self.input_image, in_path)

            t0 = time.perf_counter()
            totalsegmentator(
                in_path, out_path,
                ml=True,
                fast=fast,
                task=task,
                roi_subset=roi_subset,
                device=self.ts_device,
                quiet=True,
            )
            print(f'TotalSegmentator ({task}, fast={fast}) done in '
                  f'{time.perf_counter() - t0:0.1f}s')

            self.result_image = sitk.ReadImage(out_path)

        return self.result_image

    def get_result(self) -> sitk.Image:
        if self.result_image is None:
            raise RuntimeError("run() must be called before get_result()")
        return self.result_image

    @classmethod
    def get_label_map(cls, task: str = "total") -> dict:
        """Return the {label_id: anatomy_name} map for a TotalSegmentator task."""
        from totalsegmentator.map_to_binary import class_map
        return class_map.get(task, {})


def get_model_listing():
    """Return a list of available models and their capabilities."""
    models = [nnInteractiveWrapper, SAM2Wrapper, TotalSegmentatorWrapper]
    model_list = []
    for model in models:
        model_info = {
            "id": model.ID,
            "channels": model.CHANNELS,
            "dimensions": model.DIMENSIONS,
            "interactions": model.INTERACTIONS,
            "automatic": model.AUTOMATIC
        }
        model_list.append(model_info)
    return model_list


def instantiate_model_wrapper(repo_id: str, config: SegmentServerConfig = global_config) -> ModelWrapper:
    """Instantiate a model wrapper based on the given repo ID."""
    if repo_id == nnInteractiveWrapper.ID:
        return nnInteractiveWrapper(config)
    elif repo_id == SAM2Wrapper.ID:
        return SAM2Wrapper(config)
    elif repo_id == TotalSegmentatorWrapper.ID:
        return TotalSegmentatorWrapper(config)
    else:
        raise ValueError(f"Unknown model repo ID: {repo_id}")
