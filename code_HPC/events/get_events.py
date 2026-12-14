import pandas as pd
import json
import glob
import re
from argparse import ArgumentParser



def get_group_from_subject(sub_id, groups):
    for group_name, subjects in groups.items():
        if sub_id in subjects:
            return group_name
    return None  # or "unknown"

def get_events_video_encoding_zoom_out(df):
    events = []
    thr=1
    i=0
    for row, col in df.iterrows():
        if col['task_type']=='start_mri':
            start_time= col['onset']
            if i!=0:
                print("Multiple Start Blocks found")
            i+=1
            
        if col['task_type']=='cross_start_block':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'fixation_cross', 
                'response_time': 'n/a', 
                'hotel_id': 'n/a', 
                'stim_file': 'n/a',
                'response':'n/a', 
                'score':'n/a'
            })
            
        if col['task_type']=='video':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': 15,
                'trial_type': 'room', 
                'response_time': 'n/a', 
                'hotel_id': col['hotel'], 
                'stim_file': col['filename'],
                'response':'n/a', 
                'score':'n/a'
            })
            events.append({
                'onset': (col['onset'] - start_time +15),
                'duration': 15,
                'trial_type': 'face', 
                'response_time': 'n/a', 
                'hotel_id': col['hotel'],
                'stim_file': col['filename'],
                'response':'n/a', 
                'score':'n/a'
            })
            events.append({
                'onset': (col['onset'] - start_time +2*15),
                'duration': 15,
                'trial_type': 'sport', 
                'response_time': 'n/a', 
                'hotel_id':  col['hotel'],
                'stim_file': col['filename'],
                'response':'n/a', 
                'score':'n/a'
            })
            events.append({
                'onset': (col['onset'] - start_time +3*15),
                'duration': 15,
                'trial_type': 'landscape', 
                'response_time': 'n/a', 
                'hotel_id':  col['hotel'],
                'stim_file': col['filename'],
                'response':'n/a', 
                'score':'n/a'
            })
            events.append({
                'onset': (col['onset'] - start_time +4*15),
                'duration': 7,
                'trial_type': 'map', 
                'response_time': 'n/a', 
                'hotel_id':  col['hotel'],
                'stim_file': col['filename'], 
                'response':'n/a', 
                'score':'n/a'})
            
            duration=col['duration']
            if duration>67 + thr or duration< 67 - thr: 
                print(f"Duration time does not match expected value:{duration}, subject:{col['participant_id']}")

        if col['task_type']=='cross_resting':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'rest', 
                'response_time': 'n/a', 
                'hotel_id': col['hotel'], 
                'stim_file': 'n/a',
                'response':'n/a',
                'score':'n/a'})
            
        if col['task_type']=='valence_rating':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': "emotional_qst", 
                'response_time': col['response_time'],
                'hotel_id': col['hotel'], 
                'stim_file': col['filename'], 
                'response':col['response'],
                'score':'n/a'})
            
        if col['task_type']=='memory_rating':
            if col['question_id']==1:
                trial_type='memory_qst_R'
            elif col['question_id']==2:
                trial_type='memory_qst_F'
            elif col['question_id']==3:
                trial_type='memory_qst_S'
            elif col['question_id']==4:
                trial_type='memory_qst_L'
            else : 
                Exception("Unknown question_id")
            events.append({
            'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': trial_type, 
                'response_time': col['response_time'] ,
                'hotel_id': col['hotel'], 
                'stim_file': col['filename'], 
                'response':col['response'],
                'score':col['score']
            })
        if col['task_type']=='memory_feedback':
            if col['question_id']==1:
                trial_type='memory_feedback_R'
            elif col['question_id']==2:
                trial_type='memory_feedback_F'
            elif col['question_id']==3:
                trial_type='memory_feedback_S'
            elif col['question_id']==4:
                trial_type='memory_feedback_L'
            else : 
                Exception("Unknown question_id")
            events.append({
            'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': trial_type, 
                'response_time': col['response_time'] ,
                'hotel_id': col['hotel'], 
                'stim_file': col['filename'], 
                'response':col['response'],
                'score':'n/a'
            }) 
        if col['task_type']=='cross_pre_video':
            events.append({
            'onset': (col['onset'] - start_time),
            'duration': col['duration'],
            'trial_type': 'fixation_cross', 
            'response_time': 'n/a', 
            'hotel_id': 'n/a', 
            'stim_file': 'n/a',
            'response':'n/a', 
            'score':'n/a'
            })
    df=pd.DataFrame(events)
    return df

def get_events_video_encoding_zoom_in(df):
    events = []
    thr=1
    i=0
    for row, col in df.iterrows():

        if col['task_type']=='start_mri':
            start_time= col['onset']
            if i!=0:
                print("Multiple Start Blocks found")

            i+=1
            
        if col['task_type']=='cross_start_block':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'fixation_cross', 
                'response_time': 'n/a', 
                'hotel_id': 'n/a', 
                'stim_file': 'n/a',
                'response':'n/a', 
                'score':'n/a'
            })
            
        if col['task_type']=='video':

            
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': 7,
                'trial_type': 'map', 
                'response_time': 'n/a', 
                'hotel_id': col['hotel'], 
                'stim_file': col['filename'],
                'response':'n/a', 
                'score':'n/a'
            })
            events.append({
                'onset': (col['onset'] - start_time +7),
                'duration': 15,
                'trial_type': 'landscape', 
                'response_time': 'n/a', 
                'hotel_id': col['hotel'],
                'stim_file': col['filename'],
                'response':'n/a', 
                'score':'n/a'
            })
            events.append({
                'onset': (col['onset'] - start_time +7 +15),
                'duration': 15,
                'trial_type': 'sport', 
                'response_time': 'n/a', 
                'hotel_id':  col['hotel'],
                'stim_file': col['filename'],
                'response':'n/a', 
                'score':'n/a'
            })
            events.append({
                'onset': (col['onset'] - start_time +7+ 2*15),
                'duration': 15,
                'trial_type': 'face', 
                'response_time': 'n/a', 
                'hotel_id':  col['hotel'],
                'stim_file': col['filename'],
                'response':'n/a', 
                'score':'n/a'
            })
            events.append({
                'onset': (col['onset'] - start_time +7 +3*15),
                'duration': 15,
                'trial_type': 'room', 
                'response_time': 'n/a', 
                'hotel_id':  col['hotel'],
                'stim_file': col['filename'], 
                'response':'n/a', 
                'score':'n/a'
            })
            duration=col['duration']
            if duration>67 + thr or duration< 67 - thr: 
                print(f"Duration time does not match expected value:{duration}, subject:{col['participant_id']}")

        if col['task_type']=='cross_resting':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'rest', 
                'response_time': 'n/a', 
                'hotel_id': col['hotel'], 
                'stim_file': 'n/a',
                'response':'n/a',
                'score':'n/a'
            })
        if col['task_type']=='valence_rating':
            if(col['question_id']==1):
                trial_type='emotional_qst_1'
            elif(col['question_id']==2):
                trial_type='emotional_qst_2'
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': trial_type, 
                'response_time': col['response_time'],
                'hotel_id': col['hotel'], 
                'stim_file': col['filename'], 
                'response':col['response'],
                'score':'n/a'
            })
        if col['task_type']=='memory_rating':
            if col['question_id']==1:
                trial_type='memory_qst_L'
            elif col['question_id']==2:
                trial_type='memory_qst_S'
            elif col['question_id']==3:
                trial_type='memory_qst_F'
            elif col['question_id']==4:
                trial_type='memory_qst_R'
            else : 
                Exception("Unknown question_id")
            events.append({
            'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': trial_type, 
                'response_time': col['response_time'] ,
                'hotel_id': col['hotel'], 
                'stim_file': col['filename'], 
                'response':col['response'],
                'score':col['score']
            })
        if col['task_type']=='memory_feedback':
            if col['question_id']==1:
                trial_type='memory_feedback_L'
            elif col['question_id']==2:
                trial_type='memory_feedback_S'
            elif col['question_id']==3:
                trial_type='memory_feedback_F'
            elif col['question_id']==4:
                trial_type='memory_feedback_R'
            else : 
                Exception("Unknown question_id")
            events.append({
            'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': trial_type, 
                'response_time': col['response_time'] ,
                'hotel_id': col['hotel'], 
                'stim_file': col['filename'], 
                'response':col['response'],
                'score':'n/a'
            }) 
        if col['task_type']=='cross_pre_video':
            events.append({
            'onset': (col['onset'] - start_time),
            'duration': col['duration'],
            'trial_type': 'fixation_cross', 
            'response_time': 'n/a', 
            'hotel_id': 'n/a', 
            'stim_file': 'n/a',
            'response':'n/a', 
            'score':'n/a'
            })
    df=pd.DataFrame(events)
    return df

def get_events_memory_text(df):
    events = []
    thr=1
    i=0
    for row, col in df.iterrows():
        
        if col['task_type']=='start_mri':
            start_time= col['onset']
            if i!=0:
                print("Multiple Start Blocks found")
            i+=1

        if col['task_type']=='fixation_cross':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'fixation_cross', 
                'response_time': 'n/a', 
                'hotel_id': 'n/a', 
                'category':'n/a',
                'response': 'n/a',
                'correct':'n/a', 
                'difficulty':'n/a',
                'stim_file': 'n/a',
            })
            
        if col['task_type']=='logo_display':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'logo_display', 
                'response_time': 'n/a', 
                'hotel_id': col['hotel_id'], 
                'category':col['category'],
                'response': 'n/a',
                'correct':'n/a', 
                'difficulty':col['difficulty'],
                'stim_file': col['stim_file'],
            })
        if col['task_type']=='memory_question':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'memory_question', 
                'response_time': col['response_time'], 
                'hotel_id': col['hotel_id'], 
                'category':col['category'],
                'response': col['response'],
                'correct':col['correct'], 
                'difficulty':col['difficulty'],
                'stim_file': col['stim_file'],
            })
        if col['task_type']=='confidence_question':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'confidence_question', 
                'response_time': col['response_time'], 
                'hotel_id': col['hotel_id'], 
                'category':col['category'],
                'response': col['response'],
                'correct':'n/a', 
                'difficulty':col['difficulty'],
                'stim_file': 'n/a'
            })
    
    df=pd.DataFrame(events)
    return df
    
def get_events_memory_picture(df):
    events = []
    thr=1
    i=0

    for row, col in df.iterrows():
        
        if col['task_type']=='start_mri':
            start_time= col['onset']
            if i!=0:
                print("Multiple Start Blocks found")

            i+=1

        if col['task_type']=='fixation_cross':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'fixation_cross', 
                'response_time': 'n/a', 
                'hotel_id': 'n/a', 
                'category':'n/a',
                'response': 'n/a',
                'correct':'n/a', 
                'image_type':'n/a',
                'stim_file': 'n/a',
            })
            
        if col['task_type']=='image_display':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'image_display', 
                'response_time': 'n/a', 
                'hotel_id': col['hotel_id'], 
                'category':col['category'],
                'response': 'n/a',
                'correct':'n/a', 
                'image_type':col['image_type'],
                'stim_file': col['stim_file'],
            })
        if col['task_type']=='memory_question':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'memory_question', 
                'response_time': col['response_time'], 
                'hotel_id': col['hotel_id'], 
                'category':col['category'],
                'response': col['response'],
                'correct':col['correct'], 
                'image_type':col['image_type'],
                'stim_file': 'n/a',
            })
        if col['task_type']=='confidence_question':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'confidence_question', 
                'response_time': col['response_time'], 
                'hotel_id': col['hotel_id'], 
                'category':col['category'],
                'response': col['response'],
                'correct':'n/a', 
                'image_type':col['image_type'],
                'stim_file': 'n/a'
            })
        
    df=pd.DataFrame(events)
    return df
    
def get_events_functional_localiser(df):
    events = []
    thr=1
    i=0

    for row, col in df.iterrows():
        
        if col['event_type']=='start_mri':
            start_time= col['onset']
            if i!=0:
                print("Multiple Start Blocks found")

            i+=1

        if col['event_type']=='fixation_cross':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'fixation_cross', 
                'response_time': 'n/a', 
                'category':'n/a',
                'response': 'n/a',
                'correct':'n/a', 
                'stim_file': 'n/a',
            })
            
        if col['event_type']=='image_display':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'image_display', 
                'response_time': col['response_time'],
                'category':col['image_type'],
                'response': col['response'],
                'correct':col['is_repetition'], 
                'stim_file': col['stim_file']
            })
            
        if col['event_type']=='rest_period':
            events.append({
                'onset': (col['onset'] - start_time),
                'duration': col['duration'],
                'trial_type': 'rest_period', 
                'response_time': 'n/a', 
                'category':'n/a',
                'response': 'n/a',
                'correct':'n/a', 
                'stim_file': 'n/a'
            })

    df=pd.DataFrame(events)
    return df

def get_runs_from_files(behavior_data, subject, subject_id, task_type):
    pattern = f"{behavior_data}/{subject}/beh/log_task-{task_type}_sub-{subject_id}_run-*.csv"
    files = glob.glob(pattern)
    runs = []
    for path in files:
        match = re.search(r"_run-(\d+)\.csv$", path)
        if match:
            runs.append(match.group(1))
    runs = sorted(set(runs), key=lambda x: int(x))
    return runs
    
def main(task_types, subjects, dict_run, behavior_data, dict_group):
    for task_type in task_types:
        if  task_type=="video":
            id_run=0
        elif  task_type=="memoryT":
            id_run=1
        elif task_type=="memoryP":
            id_run=2
        elif task_type=="localiser":
            id_run=3
        else : 
            raise Exception(f"Task type {task_type} not supported")
        for subject in subjects:
            print(subject)
            group=get_group_from_subject(subject, dict_group)
            if group is None:
                raise Exception(f"Group not found for subject {subject}")
            subject_id = subject.removeprefix("sub-")
            configured_runs = []
            if dict_run.get(subject) and len(dict_run[subject]) > id_run:
                configured_runs = dict_run[subject][id_run]
            runs = configured_runs or get_runs_from_files(behavior_data, subject, subject_id, task_type)
            print(runs)
            has_multiple_runs = len(runs) > 1

            if runs:
                for run in runs:
                    if  task_type=="video":
                        if(group == "zoom-in"):
                            df=pd.read_csv(f"{behavior_data}/{subject}/beh/log_task-video_sub-{subject_id}_run-run{run}.csv", encoding="latin1")
                            df_events=get_events_video_encoding_zoom_in(df)
                        elif(group == "zoom-out"):
                            df=pd.read_csv(f"{behavior_data}/{subject}/beh/log_task-video_sub-{subject_id}_run-run{run}.csv", encoding="latin1")
                            df_events=get_events_video_encoding_zoom_out(df)
                        if has_multiple_runs:
                            filename=f"../../{subject}/ses-01/func/{subject}_ses-01_task-{task_type}_run-{run}_events.tsv"
                        else:
                            filename=f"../../{subject}/ses-01/func/{subject}_ses-01_task-{task_type}_events.tsv"
                    elif  task_type=="memoryT":
                        df=pd.read_csv(f"{behavior_data}/{subject}/beh/log_task-memoryT_sub-{subject_id}_run-{run}.csv", encoding="latin1")
                        df_events=get_events_memory_text(df)
                        if has_multiple_runs:
                            filename=f"../../{subject}/ses-02/func/{subject}_ses-02_task-{task_type}_run-{run}_events.tsv"
                        else:
                            filename=f"../../{subject}/ses-02/func/{subject}_ses-02_task-{task_type}_events.tsv"
                    elif  task_type=="memoryP":
                        df=pd.read_csv(f"{behavior_data}/{subject}/beh/log_task-memoryP_sub-{subject_id}_run-{run}.csv", encoding="latin1")
                        df_events=get_events_memory_picture(df)
                        if has_multiple_runs:
                            filename=f"../../{subject}/ses-02/func/{subject}_ses-02_task-{task_type}_run-{run}_events.tsv"
                        else:
                            filename=f"../../{subject}/ses-02/func/{subject}_ses-02_task-{task_type}_events.tsv"
                    elif task_type=="localiser":
                        df=pd.read_csv(f"{behavior_data}/{subject}/beh/log_task-{task_type}_sub-{subject_id}_run-{run}.csv", encoding="latin1")
                        df_events=get_events_functional_localiser(df)
                        if has_multiple_runs:
                            filename=f"../../{subject}/ses-02/func/{subject}_ses-02_task-{task_type}_run-{run}_events.tsv"
                        else:
                            filename=f"../../{subject}/ses-02/func/{subject}_ses-02_task-{task_type}_events.tsv"
                    else:
                        raise Exception(f"Task type {task_type} not supported")
                    df_events.to_csv(filename, sep="\t")
            else:
                if task_type=="video":
                    raise Exception("Encoding should have two runs")
                elif task_type=="memoryT":
                    df=pd.read_csv(f"{behavior_data}/{subject}/beh/log_task-memoryT_sub-{subject_id}_run-01.csv", encoding="latin1")
                    df_events=get_events_memory_text(df)
                    filename=f"../../{subject}/ses-02/func/{subject}_ses-02_task-{task_type}_events.tsv"
                elif task_type=="memoryP":
                    df=pd.read_csv(f"{behavior_data}/{subject}/beh/log_task-memoryP_sub-{subject_id}_run-01.csv", encoding="latin1")
                    df_events=get_events_memory_picture(df)
                    filename=f"../../{subject}/ses-02/func/{subject}_ses-02_task-{task_type}_events.tsv"
                elif task_type=="localiser":
                    df=pd.read_csv(f"{behavior_data}/{subject}/beh/log_task-{task_type}_sub-{subject_id}.csv", encoding="latin1")
                    df_events=get_events_functional_localiser(df)
                    filename=f"../../{subject}/ses-02/func/{subject}_ses-02_task-{task_type}_events.tsv"
                df_events.to_csv(filename, sep="\t")


if __name__ == "__main__":
    parser =  ArgumentParser()
    parser.add_argument("--config", type=str, default="config_events.json")
    args = parser.parse_args()
    
    with open(args.config, "r") as config_file:
        config = json.load(config_file)
        subjects = config["subjects"]
        task_types = config["task_types"]
        dict_run = config["dict_run"]
        behavior_data = config["behavior_data"]
        group = config["group"]
    main(config["task_types"], config["subjects"], config["dict_run"], config["behavior_data"], config["group"])
