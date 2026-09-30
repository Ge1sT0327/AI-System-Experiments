# Task 3 - collect the gesture dataset on JetBot with Jupyter Lab.
# This file is the content of the notebook "data_collect.ipynb" that lives in
# the "Hand_recognition" folder of the car. Split it into cells at the markers.

# ---------------------------------------------------------------- cell 1 ----
# Open the camera on the car and show the live picture inside Jupyter Lab.
import os
import uuid
import zipfile

import ipywidgets.widgets as widgets
from IPython.display import display
from jetbot import Camera, bgr8_to_jpeg

camera = Camera.instance(width=224, height=224)

image = widgets.Image(format="jpeg", width=300, height=300)
camera_link = widgets.jslink((camera, "value"), (image, "value"))
display(image)

# ---------------------------------------------------------------- cell 2 ----
# Create dataset/ with the five gesture folders used by the classifier.
dataset_dir = "dataset"
classes = ["stop", "left", "right", "forward", "backward"]
for name in classes:
    os.makedirs(os.path.join(dataset_dir, name), exist_ok=True)

# ---------------------------------------------------------------- cell 3 ----
# Five buttons, each with its own text box naming the class to save into.
def make_box(name):
    text = widgets.Text(value=name, description="", layout=widgets.Layout(width="100px"))
    button = widgets.Button(description="Save " + name, button_style="success",
                            layout=widgets.Layout(width="120px"))
    return widgets.VBox([text, button]), text, button

boxes = [make_box(name) for name in classes]
buttons = widgets.HBox([widgets.VBox([widgets.HTML(value="<b>%s</b>" % name), box])
                        for name, (box, _t, _b) in zip(classes, boxes)])
display(buttons)

# ---------------------------------------------------------------- cell 4 ----
# Callbacks: save the current JPEG frame with a uuid file name so that two
# pictures never collide, not even on two different cars.
def n_click(sender=None, name="stop"):
    value = getattr(sender, "value", None)
    if value is not None and str(value).strip():
        name = str(value).strip()
    target = os.path.join(dataset_dir, name)
    os.makedirs(target, exist_ok=True)
    # Save the Image widget value (already a compressed JPEG), not the camera.
    with open(os.path.join(target, "%s.jpg" % uuid.uuid4()), "wb") as f:
        f.write(image.value)

for name, (box, text, button) in zip(classes, boxes):
    button.on_click(lambda _b, t=text, n=name: n_click(t, n))

# ---------------------------------------------------------------- cell 5 ----
# Zip the whole dataset and download it to the PC that runs task 4 and task 5.
with zipfile.ZipFile("dataset.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for name in classes:
        folder = os.path.join(dataset_dir, name)
        for filename in os.listdir(folder):
            zf.write(os.path.join(folder, filename),
                     arcname=os.path.join(dataset_dir, name, filename))
print("dataset.zip ready, %d images" % sum(len(os.listdir(os.path.join(dataset_dir, n)))
                                           for n in classes))
