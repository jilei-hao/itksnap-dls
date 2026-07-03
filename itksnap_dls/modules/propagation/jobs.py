import uuid
import tempfile
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import SimpleITK as sitk

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=2)


@dataclass
class SegFlow4DJob:
    job_id: str
    options: dict  # tp_ref, tp_targets, registration_backend, lowres_factor, dilation_radius, ...
    image_4d: sitk.Image | None = None
    seg_ref: sitk.Image | None = None
    status: str = "pending"   # pending | running | completed | failed
    error: str | None = None
    results: dict = field(default_factory=dict)  # int -> sitk.Image

    def run(self):
        """Execute the propagation pipeline synchronously. Called from a background thread."""
        from segflow4d.common.types.propagation_input import PropagationInputFactory
        from segflow4d.propagation.propagation_pipeline import PropagationPipeline

        self.status = "running"
        try:
            # set_options() always calls os.makedirs(output_directory), so provide a real temp dir
            tmp_dir = tempfile.mkdtemp(prefix="segflow4d_job_")

            extra_options = {k: v for k, v in self.options.items()
                             if k not in ("tp_ref", "tp_targets")}

            prop_input = (
                PropagationInputFactory()
                .set_image_4d(self.image_4d)
                .add_tp_input_group(
                    tp_ref=self.options["tp_ref"],
                    tp_target=self.options["tp_targets"],
                    seg_ref=self.seg_ref,
                    additional_meshes_ref=None
                )
                .set_options(
                    write_result_to_disk=False,
                    output_directory=tmp_dir,
                    **extra_options
                )
                .build()
            )

            pipeline = PropagationPipeline(prop_input)
            all_tp_output = pipeline.run()

            self.results = {
                tp: data.segmentation.get_data()
                for tp, data in all_tp_output.items()
                if data.segmentation is not None
            }
            self.status = "completed"
            logger.info(f"Job {self.job_id} completed with timepoints: {list(self.results.keys())}")
        except Exception as e:
            self.status = "failed"
            self.error = str(e)
            logger.error(f"Job {self.job_id} failed: {e}", exc_info=True)


class SegFlow4DJobManager:
    def __init__(self):
        self._jobs: dict[str, SegFlow4DJob] = {}

    def create_job(self, options: dict) -> str:
        job_id = str(uuid.uuid4())
        self._jobs[job_id] = SegFlow4DJob(job_id=job_id, options=options)
        return job_id

    def get_job(self, job_id: str) -> SegFlow4DJob | None:
        return self._jobs.get(job_id)

    def delete_job(self, job_id: str) -> bool:
        if job_id in self._jobs:
            del self._jobs[job_id]
            return True
        return False

    def run_job_async(self, job_id: str):
        job = self._jobs.get(job_id)
        if job is None:
            raise ValueError(f"Job {job_id} not found")
        _executor.submit(job.run)


# Module-level singleton
segflow4d_job_manager = SegFlow4DJobManager()
