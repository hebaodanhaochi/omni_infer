import csv
import re
import os
from collections import defaultdict
import sys

def parse_log_files(root_dir):
    pattern = r'<<<Action: (.*?); Timestamp:([\d.]+); RequestID:([a-z0-9-]{45})(?:; RequestStatus:\d)?(?:; Role:\w+)?'
    data_by_request = defaultdict(dict)
    action_timestamps = {}
    engine_step_lines = []
    
    time_analysis_path = os.path.join(root_dir, "time_analysis.csv")
    engine_step_path = os.path.join(root_dir, "engine_step.csv")
    try:
        for dirpath, _, filenames in os.walk(root_dir):
            for filename in filenames:
                if filename.startswith('server_') and filename.endswith('.log'):
                    log_file_path = os.path.join(dirpath, filename)
                    print(f"Processing log file: {log_file_path}")
                    try:
                        with open(log_file_path, 'r', encoding='latin1') as file:
                            for line in file:
                                if "profile:" in line:
                                    st_idx = line.find("profile:") + len("profile: ")
                                    line = line[st_idx:]
                                    engine_step_lines.append(line)
                                    continue
                                if "<<<Action" in line: 
                                    st_idx = line.find("<<<Action")
                                    line = line[st_idx:] # skip prefix if any
                                    match = re.match(pattern, line.strip())
                                    if match:
                                        action, timestamp, request_id = match.groups()
                                        action = action.strip()
                                        timestamp = float(timestamp)
                                        data_by_request[request_id][action] = timestamp

                                        if action not in action_timestamps or timestamp < action_timestamps[action]:
                                            action_timestamps[action] = timestamp
                    except Exception as e:
                        print(f"Error reading {log_file_path}: {str(e)}")
    
        if data_by_request:
            # Sort actions by the earliest timestamp
            sorted_actions = sorted(action_timestamps.keys(), key=lambda x: action_timestamps[x])
            fieldnames = ['RequestID'] + sorted_actions
        
            # Write to CSV
            with open(time_analysis_path, 'w', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
            
                for request_id, actions in data_by_request.items():
                    row = {'RequestID': request_id}
                    # Add timestamps for each action, "-" for missing actions
                    for action in sorted_actions:
                        row[action] = actions.get(action, '-')
                    writer.writerow(row)
                print(f"Successfully parsed log files. Check {time_analysis_path}.")

        else:
            print("No valid action record found in any log files.")
        
        if len(engine_step_lines) != 0 :
            with open(engine_step_path, 'w') as file:
                file.write(
                    f"engine_step start,engine_step start,execute time,running_reqs_num_after_step,total_tokens,"
                    f"waiting_reqs_num_after_step,reqs_ids,bs_tokens,execute_model_start_time,execute_model_end_time,"
                    f"execute_model_cost_time,kv_cache_usage,kv_blocks_num,start_free_block_num,end_free_block_num,"
                    f"cost_blocks_num,engine_core_str\n"
                )
                for line in engine_step_lines:
                    line = line.replace("|", ",")
                    file.write(line)

                print(f"Successfully parsed log files. Check {engine_step_path}.")
        else:
            print("No valid engine step record found in any log files.")
    except Exception as e:
        print(f"Error occurred: {str(e)}")

if __name__ == "__main__":
    if len(sys.argv) < 2: 
        print("Please input log directory. e.g.: python parse_logs.py path/to/all_pd_logs_direcotry")
        exit()
    root_dir = sys.argv[1] 
    parse_log_files(root_dir)