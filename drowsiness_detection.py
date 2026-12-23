import cv2
import numpy as np

def calculate_ear(eye_landmarks, landmarks, width=1, height=1):
    """Calculate Eye Aspect Ratio (EAR)."""
    def dist(p1_idx, p2_idx):
        p1 = landmarks[p1_idx]
        p2 = landmarks[p2_idx]
        return np.linalg.norm([(p1.x - p2.x) * width, (p1.y - p2.y) * height])

    v1 = dist(eye_landmarks[1], eye_landmarks[5])
    v2 = dist(eye_landmarks[2], eye_landmarks[4])
    h = dist(eye_landmarks[0], eye_landmarks[3])
    ear = (v1 + v2) / (2.0 * h) if h else float('nan')
    return ear

def mean_eye_ratio(landmarks, width, height):
    left = calculate_ear([33, 160, 158, 133, 153, 144], landmarks, width, height)
    right = calculate_ear([362, 385, 387, 263, 373, 380], landmarks, width, height)
    return (left + right) / 2


def calculate_mar(mouth_landmarks, landmarks, width=1, height=1):
    """Calculate Mouth Aspect Ratio (MAR)."""
    def dist(p1_idx, p2_idx):
        p1 = landmarks[p1_idx]
        p2 = landmarks[p2_idx]
        return np.linalg.norm([(p1.x - p2.x) * width, (p1.y - p2.y) * height])

    v = dist(mouth_landmarks[1], mouth_landmarks[3])
    h = dist(mouth_landmarks[0], mouth_landmarks[2])
    mar = v / h if h else float('nan')
    return mar

def get_head_pose(landmarks, img_w, img_h):
    """Get head orientation to detect nodding or distraction."""
    # 3D model points.
    model_points = np.array([
        (0.0, 0.0, 0.0),             # Nose tip
        (0.0, 330.0, -65.0),        # Chin
        (-225.0, -170.0, -135.0),     # Left eye left corner
        (225.0, -170.0, -135.0),      # Right eye right corner
        (-150.0, 150.0, -125.0),    # Left Mouth corner
        (150.0, 150.0, -125.0)      # Right mouth corner
    ])

    # 2D image points.
    image_points = np.array([
        (landmarks[1].x * img_w, landmarks[1].y * img_h),     # Nose tip
        (landmarks[152].x * img_w, landmarks[152].y * img_h), # Chin
        (landmarks[33].x * img_w, landmarks[33].y * img_h),   # Left eye left corner
        (landmarks[263].x * img_w, landmarks[263].y * img_h), # Right eye right corner
        (landmarks[61].x * img_w, landmarks[61].y * img_h),   # Left Mouth corner
        (landmarks[291].x * img_w, landmarks[291].y * img_h)  # Right mouth corner
    ], dtype="double")

    # Camera internals
    focal_length = img_w
    center = (img_w/2, img_h/2)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]], dtype = "double"
    )

    dist_coeffs = np.zeros((4,1)) # Assuming no lens distortion
    (success, rotation_vector, translation_vector) = cv2.solvePnP(model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)

    if not success:
        return float('nan'), float('nan')

    # Convert rotation vector to rotation matrix
    rmat, _ = cv2.Rodrigues(rotation_vector)
    _, _, _, _, _, _, angles = cv2.decomposeProjectionMatrix(np.hstack((rmat, translation_vector)))
    
    pitch = angles[0] # Nodding
    yaw = angles[1]   # Looking left/right
    
    return pitch.item(), yaw.item()

