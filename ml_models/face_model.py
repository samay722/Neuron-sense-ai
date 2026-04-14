import cv2
import numpy as np
import os
try:
    from deepface import DeepFace
except ImportError:
    print("Please check if deepface is installed: pip install deepface opencv-python")

class FaceStressModel:
    def __init__(self):
        print("Loading Face Emotion (DeepFace) Model...")
        # Note: DeepFace downloads weights (~150MB) on the first run.
        
    def predict(self, image_path):
        """
        Receives an image path, detects emotions, and returns a stress score.
        """
        try:
            # Analyze emotion using DeepFace
            # enforce_detection=False allows passing images even if no face is detected perfectly
            result = DeepFace.analyze(img_path=image_path, actions=['emotion'], enforce_detection=False)
            
            # DeepFace returns a list if it finds multiple faces. We take the first one.
            if isinstance(result, list):
                result = result[0]
                
            emotions = result['emotion']
            dominant = result['dominant_emotion']
            
            # ---------------------------------------------
            # STRESS MAPPING LOGIC
            # ---------------------------------------------
            # Negative/Intense emotions contribute to higher stress
            # Positive/Neutral emotions reduce/stabilize stress
            stress_score = (
                emotions.get('angry', 0) * 0.9 + 
                emotions.get('fear', 0) * 1.0 + 
                emotions.get('sad', 0) * 0.8 + 
                emotions.get('disgust', 0) * 0.7 -
                emotions.get('happy', 0) * 0.6 -
                emotions.get('neutral', 0) * 0.2
            )
            
            # Normalize baseline
            # A completely neutral face will yield slightly negative due to the neutral penalty,
            # so we offset it by +20 or +30 so neutral is around 10-20% stress.
            final_score = int(stress_score + 25)
            
            # Cap between 0 and 100
            final_score = max(0, min(100, final_score))
            
            return {
                "score": final_score,
                "dominant_emotion": dominant,
                "raw_emotions": emotions,
                "status": "success"
            }
            
        except Exception as e:
            print(f"Face Analysis Error: {e}")
            return {
                "score": 50, # neutral fallback
                "dominant_emotion": f"error: {str(e)}", 
                "error": str(e),
                "status": "failed"
            }

if __name__ == "__main__":
    # Test block
    model = FaceStressModel()
    print("Model initialized successfully.")
