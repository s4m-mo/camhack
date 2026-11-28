import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

mp_face_mesh = mp.solutions.face_mesh
NOSE = 1

# VERIFY VERIFY VERIFY (hey, it's me, it's verity) VERIFY VERIFY VERIFY VERIFY VERIFY VERIFY VERIFY VERIFY VERIFY VERIFY VERIFY VERIFY
LEFT_EYE = [362, 385, 387, 263, 373, 380] 
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# thanks clanker
# eye aspect ratio, how closed they are. 0.2 is a good threshold for closed eyes, but it can be adjusted.
# i propose we take the min
def calculate_ear(eye_points, landmarks):
    pts = np.array([[landmarks[p].x, landmarks[p].y] for p in eye_points])
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h = np.linalg.norm(pts[0] - pts[3])
    return (v1 + v2) / (2.0 * h)

def extract_and_track_faces(images, distance_limit=0.1):
    tracked_faces = []
    
    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=10) as face_mesh:
        for frame_idx, image in enumerate(images):
            results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            current_faces = []
            
            if results.multi_face_landmarks:
                for fl in results.multi_face_landmarks:
                    lm = fl.landmark
                    # Use nose tip (landmark 1) as the spatial center reference
                    center = np.array([lm[1].x, lm[1].y])
                    ear = (calculate_ear(LEFT_EYE, lm) + calculate_ear(RIGHT_EYE, lm)) / 2.0
                    current_faces.append({'landmarks': lm, 'center': center, 'ear': ear})
            
            if frame_idx == 0:
                # Initialize tracks with the first frame's faces
                tracked_faces = [[f] for f in current_faces]
            else:
                # Match current faces to existing tracks by nearest position
                for track in tracked_faces:
                    last_center = track[-1]['center'] if track[-1] else None
                    best_match, min_dist, matched_idx = None, float('inf'), -1
                    
                    if last_center is not None:
                        for i, f in enumerate(current_faces):
                            dist = np.linalg.norm(f['center'] - last_center)
                            if dist < min_dist and dist < distance_limit:
                                min_dist, best_match, matched_idx = dist, f, i
                    
                    if best_match:
                        track.append(best_match)
                        current_faces.pop(matched_idx)
                    else:
                        track.append(None) # Face missing in this frame
                
                # Add any new faces that appeared later in the burst
                for f in current_faces:
                    tracked_faces.append([None] * frame_idx + [f])
                    
    return tracked_faces

def graft_best_faces(base_img, burst_frames, tracked_faces):
    output_img = base_img.copy()
    h_img, w_img = base_img.shape[:2]
    
    for track in tracked_faces:
        # Filter out frames where the face was missing
        valid_entries = [(i, f) for i, f in enumerate(track) if f is not None]
        if not valid_entries:
            continue
        
        # Select the frame index with the highest EAR (widest open eyes)
        best_idx, best_face = max(valid_entries, key=lambda item: item[1]['ear'])
        source_img = burst_frames[best_idx]
        
        # Calculate bounding box from face landmarks with padding
        lm = best_face['landmarks']
        x_coords = [int(p.x * w_img) for p in lm]
        y_coords = [int(p.y * h_img) for p in lm]
        
        xmin, xmax = max(0, min(x_coords) - 20), min(w_img, max(x_coords) + 20)
        ymin, ymax = max(0, min(y_coords) - 20), min(h_img, max(y_coords) + 20)
        
        face_roi = source_img[ymin:ymax, xmin:xmax]
        if face_roi.size == 0:
            continue
            
        # Create mask and blending center
        mask = np.full((ymax - ymin, xmax - xmin, 3), 255, dtype=np.uint8)
        center = ((xmin + xmax) // 2, (ymin + ymax) // 2)
        
        # Seamlessly graft onto the output image
        try:
            output_img = cv2.seamlessClone(face_roi, output_img, mask, center, cv2.NORMAL_CLONE)
        except cv2.error as e:
            print(f"Skipping face graft due to boundary error: {e}")
            
    return output_img

def process(images: list[Image.Image]) -> Image.Image:
    return graft_best_faces()
