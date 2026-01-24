from gtts import gTTS
import streamlit as st
import tempfile
import os
from pygame import mixer
import time

class AudioFeedback:
    def __init__(self):
        self.enabled = False
        self.frequency = "Major Objects Only"
        self.last_announcement = 0
        self.announcement_cooldown = 5  # seconds
        
    def enable(self):
        self.enabled = True
        
    def disable(self):
        self.enabled = False
        
    def set_frequency(self, frequency):
        self.frequency = frequency
        
    def announce_objects(self, detections):
        """Generate audio announcement for detected objects"""
        if not self.enabled:
            return
            
        # Check cooldown
        current_time = time.time()
        if current_time - self.last_announcement < self.announcement_cooldown:
            return
            
        if not detections:
            message = "No objects detected"
        else:
            # Count objects by type
            object_counts = {}
            for detection in detections:
                label = detection['label']
                object_counts[label] = object_counts.get(label, 0) + 1
            
            # Create announcement message
            if self.frequency == "Major Objects Only":
                # Announce only major objects (people, vehicles, animals)
                major_objects = {k: v for k, v in object_counts.items() 
                               if k in ['person', 'car', 'dog', 'cat']}
                if major_objects:
                    message = "Detected: " + ", ".join([f"{v} {k}{'s' if v > 1 else ''}" 
                                                      for k, v in major_objects.items()])
                else:
                    message = "Detected various objects"
            else:
                # Announce all objects
                message = "Detected: " + ", ".join([f"{v} {k}{'s' if v > 1 else ''}" 
                                                  for k, v in object_counts.items()])
        
        # Generate and play audio
        self._speak(message)
        self.last_announcement = current_time
        
    def _speak(self, text):
        """Convert text to speech and play"""
        try:
            # Create temporary file for audio
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp_file:
                # Generate speech
                tts = gTTS(text=text, lang='en', slow=False)
                tts.save(tmp_file.name)
                
                # Play audio using pygame mixer
                mixer.init()
                mixer.music.load(tmp_file.name)
                mixer.music.play()
                
                # Wait for playback to complete
                while mixer.music.get_busy():
                    time.sleep(0.1)
                    
                mixer.quit()
                
                # Clean up
                os.unlink(tmp_file.name)
                
        except Exception as e:
            st.error(f"Audio playback error: {e}")