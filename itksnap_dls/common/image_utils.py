import gzip
import json
import base64
import numpy as np
import SimpleITK as sitk
import requests


# Server configuration
class SegmentServerConfig:
    hf_models_path: str = None
    device: str = None
    n_cpu_threads = 2
    https_verify = True
    https_enabled = True


# Global config singleton
global_config = SegmentServerConfig()


def config_hf_backend():
    import huggingface_hub as hf
    import urllib3
    print(f'Configuring Huggingface HTTP backend, verify={global_config.https_verify}')
    if hasattr(hf, 'configure_http_backend'):
        def backend_factory_requests() -> requests.Session:
            session = requests.Session()
            session.verify = global_config.https_verify
            return session
        hf.configure_http_backend(backend_factory=backend_factory_requests)
    elif hasattr(hf, 'set_client_factory'):
        import httpx
        print(f'Configuring Huggingface HTTP client, verify={global_config.https_verify}')
        class _PersistentHTTPXClient(httpx.Client):
            def close(self):
                pass
        hf.set_client_factory(lambda: _PersistentHTTPXClient(verify=global_config.https_verify))
    if not global_config.https_verify:
        urllib3.disable_warnings()
        print('*** Warning: HTTPS verification is disabled! ***')


def read_sitk_image(contents: bytes, metadata: str) -> sitk.Image:
    """Decode a gzip-compressed float32 binary blob + JSON metadata into a SimpleITK image."""
    print(f'arr_gz size: {len(contents)}, first byte: {contents[0]:d}, second byte: {contents[1]:d}')
    contents_raw = gzip.decompress(contents)
    array = np.frombuffer(contents_raw, dtype=np.float32)

    metadata_dict = json.loads(metadata)
    if metadata_dict['components_per_pixel'] != 1:
        dim = metadata_dict['dimensions'][::-1] + [metadata_dict['components_per_pixel']]
        array = array.reshape(dim)
        sitk_image = sitk.GetImageFromArray(array, isVector=True)
    else:
        dim = metadata_dict['dimensions'][::-1]
        array = array.reshape(dim)
        sitk_image = sitk.GetImageFromArray(array, isVector=False)

    print(f'Received image of shape {sitk_image.GetSize()} with {sitk_image.GetNumberOfComponentsPerPixel()} components per pixel')
    return sitk_image


def read_sitk_image_4d(contents: bytes, metadata: str) -> sitk.Image:
    """Decode a gzip-compressed float32 binary blob into a 4D SimpleITK image.

    Metadata JSON fields:
      dimensions     : [x, y, z] spatial size (ITK order)
      num_timepoints : number of timepoints
      spacing        : [dx, dy, dz]
      origin         : [ox, oy, oz]
      direction      : 9 floats, row-major 3x3 direction cosine matrix
    Binary layout: float32, numpy shape [t, z, y, x]
    """
    contents_raw = gzip.decompress(contents)
    array = np.frombuffer(contents_raw, dtype=np.float32)

    metadata_dict = json.loads(metadata)
    x, y, z = metadata_dict['dimensions']
    t = metadata_dict['num_timepoints']
    spacing = metadata_dict.get('spacing', [1.0, 1.0, 1.0])
    origin = metadata_dict.get('origin', [0.0, 0.0, 0.0])
    direction = metadata_dict.get('direction', [1, 0, 0, 0, 1, 0, 0, 0, 1])

    array = array.reshape(t, z, y, x)

    tp_images = []
    for i in range(t):
        img = sitk.GetImageFromArray(array[i])
        img.SetSpacing(spacing)
        img.SetOrigin(origin)
        img.SetDirection(direction)
        tp_images.append(img)

    image_4d = sitk.JoinSeries(tp_images)
    print(f'Received 4D image of shape {image_4d.GetSize()} ({t} timepoints)')
    return image_4d


def encode_seg_result(sitk_image: sitk.Image) -> str:
    """Encode a segmentation image as base64(gzip(int8 binary)), matching the existing API format."""
    arr = np.where(sitk.GetArrayFromImage(sitk_image) > 0, 1, 0).astype(np.int8)
    arr_gz = gzip.compress(arr.tobytes())
    return base64.b64encode(arr_gz)


def encode_label_result(sitk_image: sitk.Image, dtype=np.int16) -> str:
    """Encode a MULTI-LABEL segmentation as base64(gzip(<dtype> binary)).

    Unlike encode_seg_result (which binarizes to int8 for single-object
    interactive masks), this preserves distinct label values -- required for
    automatic multi-label output such as TotalSegmentator. The client reshapes
    using the dimensions of the image it uploaded; the endpoint reports dtype.
    """
    arr = sitk.GetArrayFromImage(sitk_image).astype(dtype)
    arr_gz = gzip.compress(arr.tobytes())
    return base64.b64encode(arr_gz)
