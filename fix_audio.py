import subprocess
from pathlib import Path

def merge_audio(original_video_path, colorized_video_path, output_path):
    """Merges audio from original video into the colorized video if it exists."""
    # Check if original video has audio
    cmd_check = [
        "ffmpeg", "-i", str(original_video_path)
    ]
    
    process = subprocess.Popen(cmd_check, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    _, stderr = process.communicate()
    
    has_audio = "Audio:" in stderr
    
    if not has_audio:
        print("No audio found in original video, skipping merge.")
        import shutil
        shutil.copy(colorized_video_path, output_path)
        return True
        
    print("Merging audio...")
    cmd = [
        "ffmpeg", "-y",
        "-i", str(colorized_video_path),
        "-i", str(original_video_path),
        "-c:v", "copy",
        "-c:a", "aac",
        "-map", "0:v:0",
        "-map", "1:a:0",
        str(output_path)
    ]
    
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    _, stderr = process.communicate()
    
    if process.returncode != 0:
        print(f"Audio merge failed:\n{stderr}")
        return False
        
    print("Audio merged successfully.")
    return True

