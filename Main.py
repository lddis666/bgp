from Train import Train,PublicTest,FineTune
from Train_Baseline import Train_Baseline
from datetime import datetime
import argparse
import logging
import os




current_time = datetime.now()
formatted_time = current_time.strftime("%Y-%m-%d-%H-%M-%S")
TIMESTAMP=formatted_time
os.makedirs('./log',exist_ok=True)
os.makedirs(f'./weights',exist_ok=True)
log_file_path = './log/'+TIMESTAMP+'.log'

logger = logging.getLogger('logger')
logger.setLevel(logging.DEBUG)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)
logger.addHandler(console_handler)
logger.addHandler(file_handler)
logger.info(TIMESTAMP+'\n')

parser = argparse.ArgumentParser(description="Set Up Your Arugments")
subparsers = parser.add_subparsers(dest='type')
parser_train = subparsers.add_parser('train', help='Training mode')               
parser_train.add_argument('--model', type=str, default='LSTM', help='Choose Your Model!',required=True,choices=['LSTM','SA_LSTM','BGP-Sherlock'])
parser_train.add_argument('--Multi_Classification', type=bool, default=False, help='if Need Multi_Classification')
parser_train.add_argument('--Baseline_Feature', type=bool, default=False, help='if Need Baseline_Feature')
parser_train.add_argument('--resource', type=bool, default=True, help='Monitor resource consumption')
parser_ft = subparsers.add_parser('fine-tune', help='Fine-Tuning mode')
parser_ft.add_argument('--path', type=str, help='the Path of Model Weights',required=True)
parser_train_bl = subparsers.add_parser('train_baseline', help='Training Baseline mode')
args = parser.parse_args()

if args.type == 'train':
    model = args.model
    Multi_Classification = args.Multi_Classification
    Baseline_Feature = args.Baseline_Feature
    Resource = args.resource
#     for w in [5,10,20,30,40,50,60,70,80,90]:
    for w in [80]:
        Train(WINDOW_SIZE=w,LOGGER=logger,Model_Name=model,Multi_Classification=Multi_Classification,Baseline_Feature = Baseline_Feature,TIMESTAMP=TIMESTAMP,Resource = Resource)
elif args.type == 'train_baseline':
    Train_Baseline(LOGGER=logger)
else:
    path = args.path
    PublicTest(Model_Path = path,LOGGER=logger,TIMESTAMP=TIMESTAMP)

    # FineTune(Model_Path = path,LOGGER=logger) 





