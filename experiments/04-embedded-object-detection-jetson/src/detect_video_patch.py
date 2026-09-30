"""Task 6 -- the completed video-writer block of the YOLOv5 ``detect.py``.

The task book asks for the three blanks inside the video branch of the
"Save results (image with detections)" block (about lines 223-226 of
``detect.py``). The blanks are::

    # Save results (image with detections)
    if save_img:
        if dataset.mode == 'image':
            cv2.imwrite(save_path, im0)
        else:  # 'video' or 'stream'
            if vid_path[i] != save_path:  # new video
                vid_path[i] = save_path
                if isinstance(vid_writer[i], cv2.VideoWriter):
                    vid_writer[i].release()
                if vid_cap:  # video
                    fps = ???       -> vid_cap.get(cv2.CAP_PROP_FPS)
                    w = ???         -> int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = ???         -> int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                else:  # stream
                    fps, w, h = 30, im0.shape[1], im0.shape[0]
                    save_path += '.mp4'
                vid_writer[i] = cv2.VideoWriter(...)

``save_video_results`` below reproduces exactly that block inside a function, so
this file stays valid, importable Python while still showing the patch. The only
adaptation is that the loop index ``i`` and the ``dataset`` object are passed in
as arguments (``index`` and ``dataset_mode``) instead of being closed over.
"""
import os

import cv2


def save_video_results(im0, save_img, save_path, dataset_mode, vid_path,
                       vid_writer, vid_cap, index):
    """Completed "Save results" block from ``detect.py``.

    Args:
        im0: the rendered frame (numpy array, BGR) with detections drawn on it.
        save_img: whether writing results to disk is enabled at all.
        save_path: destination path of the current source.
        dataset_mode: ``dataset.mode`` -- ``'image'``, ``'video'`` or ``'stream'``.
        vid_path: list of per-source output paths (mutated in place).
        vid_writer: list of per-source ``cv2.VideoWriter`` handles (mutated in place).
        vid_cap: the ``cv2.VideoCapture`` of the current source, or ``None`` for a stream.
        index: index of the current source (the ``i`` of the original loop).

    Returns:
        The (possibly ``'.mp4'``-suffixed) ``save_path``.
    """
    if save_img:
        if dataset_mode == 'image':
            cv2.imwrite(save_path, im0)
        else:  # 'video' or 'stream'
            if vid_path[index] != save_path:  # new video
                vid_path[index] = save_path
                if isinstance(vid_writer[index], cv2.VideoWriter):
                    vid_writer[index].release()
                if vid_cap:  # video
                    fps = vid_cap.get(cv2.CAP_PROP_FPS)
                    w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                else:  # stream
                    fps, w, h = 30, im0.shape[1], im0.shape[0]
                    save_path += '.mp4'
                vid_writer[index] = cv2.VideoWriter(
                    save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    return save_path


# ---------------------------------------------------------------------------
# Reference notes (not part of detect.py)
# ---------------------------------------------------------------------------
NOTES = """
The three blanks hold:
    fps = vid_cap.get(cv2.CAP_PROP_FPS)                 # frames per second of the source
    w   = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))    # frame width  (pixels)
    h   = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))   # frame height (pixels)

The writer itself:
    vid_writer[i] = cv2.VideoWriter(
        save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

Remarks
- The stream branch keeps a hard-coded 30 fps because a camera stream has no
  reliable CAP_PROP_FPS; the frame size is taken from the rendered image im0.
- OpenCV returns the frame size as a float, so int() is required: VideoWriter
  rejects a float tuple and the process aborts with a size assertion.
- The fourcc 'mp4v' writes an .mp4 container and is available in the OpenCV
  build shipped with JetPack 4.5.
- YOLOv5 keeps one writer per source, hence the vid_writer[i] indexing and the
  release() of the previous writer whenever the save path changes.
"""


def demo_writer(image_size, path='out.mp4', fps=30):
    """Minimal standalone illustration of the filled-in writer construction."""
    w, h = int(image_size[0]), int(image_size[1])
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    return cv2.VideoWriter(path, fourcc, fps, (w, h)), os.path.abspath(path)
