import time
import os
import shutil
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import requests
import logging

logging.basicConfig(level=logging.INFO)

class HospitalHandler(FileSystemEventHandler):
    def __init__(self, input_dir, output_dir, api_url):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.api_url = api_url
        
    def on_created(self, event):
        if event.is_directory:
            logging.info(f"New case detected: {event.src_path}")
            self.process_case(event.src_path)

    def process_case(self, case_path):
        # Allow time for files to copy
        time.sleep(2) 
        
        files = os.listdir(case_path)
        required = ["t1", "t1ce", "t2", "flair"]
        upload_files = []
        
        for req in required:
            # Find matching file
            match = next((f for f in files if req in f and f.endswith(".nii.gz")), None)
            if match:
                f_path = os.path.join(case_path, match)
                upload_files.append(('files', (match, open(f_path, 'rb'), 'application/octet-stream')))
            else:
                logging.error(f"Missing {req} in {case_path}")
                return

        if len(upload_files) == 4:
            logging.info(f"Sending {case_path} to Inference API...")
            try:
                # Call local API
                resp = requests.post(f"{self.api_url}/predict/segmentation", files=upload_files)
                if resp.status_code == 200:
                    logging.info(f"Success! Result: {resp.json()}")
                    # Here we would download the result mask and save to output_dir
                else:
                    logging.error(f"API Error: {resp.text}")
            except Exception as e:
                logging.error(f"Connection failed: {e}")
            finally:
                for _, (_, f_obj, _) in upload_files:
                    f_obj.close()
        
def run_watcher(input_folder="hospital_inbox", output_folder="hospital_outbox"):
    os.makedirs(input_folder, exist_ok=True)
    os.makedirs(output_folder, exist_ok=True)
    
    event_handler = HospitalHandler(input_folder, output_folder, "http://127.0.0.1:8000")
    observer = Observer()
    observer.schedule(event_handler, input_folder, recursive=False)
    observer.start()
    
    logging.info(f"Watching {input_folder} for new cases...")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

if __name__ == "__main__":
    run_watcher()
