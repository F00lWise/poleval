import os
import pathlib

def restore_timestamps(timestamp_file, file_directory):
    with open(timestamp_file, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) != 2:
                print(f"Skipping malformed line: {line.strip()}")
                continue
            
            filename, timestamp = parts
            filename = os.path.join(file_directory, filename)
            try:
                timestamp = float(timestamp)
                if os.path.exists(filename):
                    os.utime(filename, (timestamp, timestamp))
                    print(f"Updated: {filename} -> {timestamp}")
                else:
                    print(f"File not found: {filename}")
            except ValueError:
                print(f"Invalid timestamp for {filename}: {timestamp}")

if __name__ == "__main__":
    os.chdir(os.path.dirname(__file__))
    restore_timestamps("timestamps_RGA.txt", './RGA')  
    restore_timestamps("timestamps_xps.txt", './xps')  