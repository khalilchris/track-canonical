"""Settings of the Kubric-IDState generator.

[paper]  stated in the manuscript.
[choice] not stated in the manuscript; picked for this implementation (see README.md).
"""

SPLIT_VIDEOS = {"probe_train": 6000, "val": 2000, "test": 2000}  # [paper]
NUM_FRAMES = 32  # [paper]
MIN_OBJECTS, MAX_OBJECTS = 3, 8  # [paper]
GALLERY_SIZE = 32  # [paper] retrieval gallery / candidate identities
FRAGMENT_LEN = 8  # [paper]

# [paper] partitions use disjoint object families.
# [choice] objects are Google Scanned Objects and a family is a GSO category. Related categories are
# kept in one partition; the 216 objects without a category are unused, as their family is unknown.
FAMILIES = {
    "probe_train": ["Shoe", "Toys", "Action Figures", "Stuffed Toys", "Legos", "Board Games"],
    "val": ["Bottles and Cans and Cups", "Bag", "Hat"],
    "test": ["Consumer Goods", "Media Cases", "Headphones", "Keyboard", "Mouse", "Camera", "Car Seat"],
}

# [choice] factorial groups: one target slot re-rendered with GALLERY_SIZE identities.
# They are rendered in addition to the 10,000 videos.
FACTORIAL_GROUPS = {"val": 16, "test": 64}

# Everything below is [choice]; ranges follow the public MOVi workers where one exists.
RESOLUTION = 256
FRAME_RATE, STEP_RATE = 12, 240
SAMPLES_PER_PIXEL = 64
FOCAL_LENGTH, SENSOR_WIDTH = 35.0, 32.0
OBJECT_SIZE = (0.75, 2.5)  # longest bounding-box side, log-uniform
SPAWN_REGION = ((-3.5, -3.5, 0.3), (3.5, 3.5, 4.5))
MAX_SPEED = 3.0
CAMERA_SHELL, CAMERA_MIN_HEIGHT, CAMERA_MAX_MOVE = (8.0, 12.0), 1.0, 4.0
SUN_ELEVATION = (25.0, 80.0)  # degrees
SUN_AZIMUTH_DRIFT = 45.0  # max change over the video, degrees
SUN_INTENSITY = (1.0, 5.0)  # log-uniform, at the first and last frame
AMBIENT_INTENSITY = (0.2, 1.0)  # log-uniform, constant within a video

# An observation is valid if the object is sufficiently visible.
MIN_VISIBLE_FRACTION, MIN_VISIBLE_PIXELS = 0.10, 64

ASSET_URL = "https://storage.googleapis.com/kubric-public/assets"
