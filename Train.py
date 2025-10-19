from Model import TransformerEncoder
from Model import BGP_Sherlock
from Model import SA_LSTM
from Model import LSTM
from Dataset import BGP_Dataset
from Dataset import BGP_Dataset_Loader
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.nn as nn
from tqdm import tqdm
import torch
import numpy as np
import gc
import os
from sklearn.metrics import classification_report
from sklearn.metrics import f1_score
import pandas as pd
import matplotlib.pyplot as plt
import time


def log_memory_usage(tag=""):
    allocated = torch.cuda.memory_allocated() / 1024**2  # 转为MB
    reserved = torch.cuda.memory_reserved() / 1024**2  # 转为MB
    max_memory = torch.cuda.max_memory_allocated()/ 1024**2

    # max_reserved = torch.cuda.max_memory_reserved()/ 1024**2
    
    print(f"[{tag}] Allocated memory: {allocated:.2f} MB, Reserved memory: {reserved:.2f} MB, Max:{max_memory:.2f}")
    import subprocess
    gpu_usage = subprocess.check_output("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader", shell=True)
    print(f"GPU Utilization: {gpu_usage.decode('utf-8').strip()}")

    from GPUtil import getGPUs

    for gpu in getGPUs():
        print(f"GPU {gpu.id}: Memory used: {gpu.memoryUsed} MB")


def Train(WINDOW_SIZE,LOGGER,Multi_Classification,Model_Name,Baseline_Feature,TIMESTAMP,Resource):
    weights_save_dir = f'./weights/{Model_Name}/{TIMESTAMP}'
    os.makedirs(weights_save_dir,exist_ok=True)
    LOGGER.info('--BEGIN TRAINING--')
    LOGGER.info('----HYPERPARAMETER CONFIGURATION----')
    LOGGER.info('WINDOW_SIZE: '+str(WINDOW_SIZE))
    LOGGER.info('Model_NAME: '+Model_Name)
    LOGGER.info('Multi_Classification: '+ str(Multi_Classification))
    LOGGER.info('Baseline_Feature: '+ str(Baseline_Feature))
    LOGGER.info('------------------------------------\n\n')


    LOGGER.info('----LOAD DATASETS----')

    bgp_dataset_loader = BGP_Dataset_Loader(WINDOW_SIZE = WINDOW_SIZE, Multi_Classification = Multi_Classification,Baseline_Feature = Baseline_Feature)
    train_data = bgp_dataset_loader.get_dataset('train')
    valid_data = bgp_dataset_loader.get_dataset('valid')
    test_data = bgp_dataset_loader.get_dataset('test') 
    LOGGER.info(f'TRAIN: {len(train_data)}')
    LOGGER.info(f'VALID: {len(valid_data)}')
    LOGGER.info(f'TEST: {len(test_data)}')
    train_loader = DataLoader(dataset=train_data, batch_size=64, shuffle=True, drop_last = False)
    valid_loader = DataLoader(dataset=valid_data, batch_size=64, shuffle=True, drop_last = False)
    test_loader = DataLoader(dataset=test_data, batch_size=64, shuffle=True, drop_last = False)
    LOGGER.info('---------------------\n\n')


    def load_model(model_name):
        if model_name == 'BGP-Sherlock':
            model =BGP_Sherlock(WINDOW_SIZE,train_data.input_size,3,Multi_Classification = Multi_Classification)
        elif model_name == 'LSTM':
            model = LSTM(WINDOW_SIZE, INPUT_SIZE=train_data.input_size, Hidden_SIZE=train_data.input_size,LSTM_layer_NUM=3,Multi_Classification = Multi_Classification)
        elif model_name == 'SA_LSTM':
            model = SA_LSTM(WINDOW_SIZE, INPUT_SIZE=train_data.input_size, Hidden_SIZE=train_data.input_size,LSTM_layer_NUM=3,Multi_Classification=Multi_Classification)
        elif model_name == 'TransformerEncoder':
            model = TransformerEncoder(train_data.input_size)
        model = model.cuda()
        
        return model

    def compute_accuracy(y_pre,y):
        prediction = y_pre.argmax(axis=1)
        cmp= prediction.type(y.dtype)==y
        return float(cmp.type(y.dtype).sum())

    def find_max_index(lst):
        max_index = 0
        for i in range(1, len(lst)):
            if lst[i] > lst[max_index]:
                max_index = i
        return max_index




    model = load_model(Model_Name)
    total_params = sum(p.numel() for p in model.parameters())
    LOGGER.info(f'Total number of parameters: {total_params}')
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    lr_list = [0.001,0.0005,0.0005,0.0004,0.0003,0.00001]
    f1_score_list = []
    LOGGER.info('----TRAINING PROCESS----')
    time_list = []
    for epoch in range(6):
        model.train()
        for param_group in optimizer.param_groups:
                param_group['lr'] = lr_list[epoch]
        if Resource:
            start_time = time.time() 
        cnt = 0
        for i, (X, y) in enumerate(tqdm(train_loader)):
            X = X.cuda()
            y = y.cuda()
            cnt+=1
            predict_y  = model(X)
            loss = criterion(predict_y,y)
            optimizer.zero_grad()
            loss.backward()
            # log_memory_usage(f"End of epoch {epoch + 1}")
            optimizer.step()
            # log_memory_usage(f"End of epoch {epoch + 1}")
            del X,y
            gc.collect()        
            torch.cuda.empty_cache()

        if Resource:
            end_time = time.time()
            training_time = end_time - start_time  # 计算训练时间
            LOGGER.info(f"Training time: {training_time/cnt} seconds\n")
            time_list.append(training_time/cnt)
            log_memory_usage(f"End of epoch {epoch + 1}")
        result_y = []
        truth_y = []
        model.eval()
        with torch.no_grad():
            for X_, y_ in valid_loader:
                X_ = X_.cuda()
                output  = model(X_)
                predict_y = output.argmax(axis=1)
                result_y.append(predict_y.cpu().data.numpy().reshape(-1))
                truth_y.append(y_.data.numpy().reshape(-1))
        result_y = np.concatenate(result_y)
        truth_y = np.concatenate(truth_y)
        accuracy = float(np.sum(result_y == truth_y)) / float(truth_y.size)
        log = 'Epoch: {} | train loss: {:.4f} | valid accuracy: {:.2f}'.format(epoch, loss.cpu().data.numpy(), accuracy)
        LOGGER.info(log)
        if Multi_Classification:
            temp_str = classification_report(y_true=truth_y, y_pred=result_y,target_names=['Normal','Prefix Hijack','Route Leak','Outage','Path Hijack','Legitimate Route Hijack'])
        else:
            temp_str = classification_report(y_true=truth_y, y_pred=result_y,target_names=['Nomarl','Anomaly'])
        temp_f1 = f1_score(y_pred=result_y, y_true=truth_y, average='macro')

        LOGGER.info(temp_str)
        print('temp_f1', temp_f1)
        f1_score_list.append(temp_f1)
        torch.save(model,f'{weights_save_dir}/{Model_Name}_{WINDOW_SIZE}_{Multi_Classification}_{Baseline_Feature}_{epoch}.pth')

    if Resource:
        print(f'Average Training Time: {sum(time_list) / len(time_list)} \n')
        LOGGER.info(f'Average Training Time: {sum(time_list) / len(time_list)} \n')
    LOGGER.info('------------------------\n\n')


    LOGGER.info('----TESTING PROCESS----')
    torch.cuda.reset_peak_memory_stats()
    max_epoch = find_max_index(f1_score_list)
    LOGGER.info(f'LOAD PARAMETERS FOR EPOCH {max_epoch}')
    model = torch.load(f'{weights_save_dir}/{Model_Name}_{WINDOW_SIZE}_{Multi_Classification}_{Baseline_Feature}_{max_epoch}.pth')
    model.eval()
    result_y = []
    truth_y = []

    if Resource:
        start_time = time.time() 
    with torch.no_grad():
        cnt = 0
        for X_, y_ in test_loader:
            cnt+=1
            X_ = X_.cuda()
            output  = model(X_)
            predict_y = output.argmax(axis=1)
            result_y.append(predict_y.cpu().data.numpy().reshape(-1))
            truth_y.append(y_.data.numpy().reshape(-1))
    if Resource:
        end_time = time.time()
        testing_time = end_time - start_time  # 计算训练时间
        print(f"Testing time: {testing_time/cnt} seconds")
        LOGGER.info(f"Testing time: {testing_time/cnt} seconds\n")
        log_memory_usage(f"Inference ")



    result_y = np.concatenate(result_y)
    truth_y = np.concatenate(truth_y)
    accuracy = float(np.sum(result_y == truth_y)) / float(truth_y.size)


    if Multi_Classification:
        temp_str = classification_report(y_true=truth_y, y_pred=result_y,target_names=['Normal','Prefix Hijack','Route Leak','Outage','Path Hijack','Legitimate Route Hijack'])
    else:
        temp_str = classification_report(y_true=truth_y, y_pred=result_y,target_names=['Nomarl','Anomaly'])
    temp_f1 = f1_score(y_pred=result_y, y_true=truth_y, average='macro')
    LOGGER.info(temp_str)
    LOGGER.info('-----------------------\n\n')
    # print('temp_f1', temp_f1)


def set_next_true(sequence):
    for i in range(len(sequence)-1,-1,-1):
        # print(i)
        if sequence[i] and i < len(sequence) - 1:
            sequence[i + 1] = True
    return sequence

def show(plt,dataset_path,anomaly_length,name,model_path,LOGGER):
    model = torch.load(model_path)
    model.eval()
    WINDOW_SIZE = model.WINDOW_SIZE
    temp = pd.read_csv(dataset_path)
    event_x = temp.values[360-WINDOW_SIZE-60+1:360+anomaly_length+60]
    length = len(event_x) - WINDOW_SIZE+1
    tempx = event_x[0:WINDOW_SIZE, :]
    tempx = tempx[np.newaxis, :]
    temp_X = tempx
    temp_Y = [0]
    for step in range(1, length,1):
        now = step
        tempx = event_x[now:now + WINDOW_SIZE, :]
        tempx = tempx[np.newaxis, :]
        temp_X = np.concatenate((temp_X, tempx), axis=0)
        if now >= 60 and now < 60+anomaly_length:
            temp_Y.append(1)
        else:
            temp_Y.append(0)
    X_all = temp_X
    Y_all = temp_Y        
    X = torch.tensor(X_all,dtype=torch.float32)
    Y = torch.tensor(Y_all,dtype=torch.int64)        
    data_set = BGP_Dataset(X,Y)
    loader = DataLoader(dataset=data_set, batch_size=128, shuffle=False, drop_last = False)
    result_y = []
    truth_y = []
    with torch.no_grad():
        for X_, y_ in loader:
            X_ = X_.cuda()
            output  = model(X_)
            predict_y = output.argmax(axis=1)
            result_y.append(predict_y.cpu().data.numpy().reshape(-1))
            truth_y.append(y_.data.numpy().reshape(-1))
        result_y = np.concatenate(result_y)
        truth_y = np.concatenate(truth_y)
    # log_memory_usage(f"Test ")
    accuracy = float(np.sum(result_y == truth_y)) / float(truth_y.size)
    LOGGER.info(f'{name} accuracy: {accuracy}')


    # if model.classifier.out_features == 2:
    x_0 = [i for i, value in enumerate(result_y) if value == 0]
    x_1 = [i for i, value in enumerate(result_y) if value == 1]
    
    plt.scatter(x_0, [0] * len(x_0), color='green', label='Normal',s=5)
    plt.scatter(x_1, [1] * len(x_1), color='red' ,label='Anomaly',s=5)
    plt.axvline(x=60, color='blue', linestyle='-', linewidth=2)
    plt.axvline(x=60+anomaly_length, color='blue', linestyle='-', linewidth=2)
    plt.text(60, -0.75, 'begin', color='black', ha='center', va='bottom')
    plt.text(60+anomaly_length, -0.75, 'end', color='black', ha='center', va='bottom')
    plt.set_ylim(-0.5, 1.5) 
    # plt.set_ylabel('label')
    plt.set_xticks([]) 
    plt.set_title(name)

    # else:
    #     x_0 = [i for i, value in enumerate(result_y) if value == 0]
    #     x_1 = [i for i, value in enumerate(result_y) if value == 1]
    #     x_2 = [i for i, value in enumerate(result_y) if value == 2]
    #     x_3 = [i for i, value in enumerate(result_y) if value == 3]
    #     x_4 = [i for i, value in enumerate(result_y) if value == 4]
    #     x_5 = [i for i, value in enumerate(result_y) if value == 5]
        
    #     plt.scatter(x_0, [0] * len(x_0), color='green', label='Normal',s=5)
    #     plt.scatter(x_1, [1] * len(x_1), color='red' ,label='Prefix Hijack',s=5)
    #     plt.scatter(x_2, [2] * len(x_2), color='orange', label='Route Leak',s=5)
    #     plt.scatter(x_3, [3] * len(x_3), color='purple' ,label='Outage',s=5)
    #     plt.scatter(x_4, [4] * len(x_4), color='brown', label='Path Hijack',s=5)
    #     plt.scatter(x_5, [5] * len(x_5), color='tomato' ,label='Legitimate Route Hijack',s=5)


    #     plt.axvline(x=60, color='blue', linestyle='-', linewidth=2)
    #     plt.axvline(x=60+anomaly_length, color='blue', linestyle='-', linewidth=2)
    #     plt.text(60, -1.1, 'begin', color='black', ha='center', va='bottom')
    #     plt.text(60+anomaly_length, -1.1, 'end', color='black', ha='center', va='bottom')
    #     plt.set_ylim(-0.5, 5.5) 
    #     plt.set_ylabel('label')
    #     plt.set_xticks([]) 
    #     plt.set_title(name)


def PublicTest(LOGGER,Model_Path,TIMESTAMP):
    os.makedirs('./pic',exist_ok=True)
    LOGGER.info('--PUBLICDATA TEST--')
    file_list = ['./bgp_data/public/Route Leak_2_9121_1103880000.csv','./bgp_data/public/Route Leak_2_4761_1396463100.csv','./bgp_data/public/Route Leak_2_4788_1434098580.csv','./bgp_data/public/Route Leak_2_200759_1461345000.csv']
    anomaly_length_list = [627*2,150*2,182*2,115*2]
    name_list = ['TTNet','IndoSat','TM','AWS']
    # fig, axs = plt.subplots(1, 4, figsize=(14, 2)) 
    # for i in range(4):
    #     show(axs[i],file_list[i],anomaly_length_list[i],name_list[i],Model_Path,LOGGER)
    # handles, labels = axs[0,0].get_legend_handles_labels()

    fig, axs = plt.subplots(2, 2, figsize=(7, 4))
    for i in range(2):
        for j in range(2):
            show(axs[i,j],file_list[i*2+j],anomaly_length_list[i*2+j],name_list[i*2+j],Model_Path,LOGGER)
       


    # plt.tight_layout()
    
    handles, labels = axs[0,0].get_legend_handles_labels()
    fig.legend(handles[:2], labels[:2],loc='upper center', bbox_to_anchor=(0.518, 1.1), ncol=2,handletextpad=0, columnspacing=0)
    plt.savefig(f'./pic/{TIMESTAMP}.pdf',format='pdf',bbox_inches='tight')
    plt.subplots_adjust(wspace=0.1) 
    # plt.show()
    plt.close()
    LOGGER.info('-------------------')


def get_param_groups(model):
    param_groups = [
        {'params': [], 'lr': 0.0001},  
        {'params': [], 'lr': 0.005}, 
    ]

    for name, param in model.named_parameters():
        if "classifier" in name:
            param_groups[1]['params'].append(param)
        else:
            param_groups[0]['params'].append(param)
    
    return param_groups

def FineTune(Model_Path,LOGGER):
    LOGGER.info('--FINE TUNING--')
    model = torch.load(Model_Path)
    WINDOW_SIZE = model.WINDOW_SIZE
    bgp_dataset_loader = BGP_Dataset_Loader(WINDOW_SIZE = WINDOW_SIZE,Public_Test=True)
    for type in ['A','B','C','D']:
        LOGGER.info(f'----TYPE {type}----')
        train_dataset,eval_dataset = bgp_dataset_loader.get_test_dataset(type)
        train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True, drop_last = False)
        eval_loader = DataLoader(dataset=eval_dataset, batch_size=64, shuffle=True, drop_last = False)
        criterion = nn.CrossEntropyLoss()
        
        param_groups = get_param_groups(model)
        # optimizer = optim.Adam(param_groups, lr=0.000005)
        optimizer = optim.Adam(param_groups, lr=0.005)

        LOGGER.info(f'BEFORE:')
        result_y = []
        truth_y = []
        model = torch.load(Model_Path)
        with torch.no_grad():
            for X_, y_ in eval_loader:
                X_ = X_.cuda()
                model.eval()
                output  = model(X_)
                predict_y = output.argmax(axis=1)
                result_y.append(predict_y.cpu().data.numpy().reshape(-1))
                truth_y.append(y_.data.numpy().reshape(-1))
        result_y = np.concatenate(result_y)
        truth_y = np.concatenate(truth_y)

        temp_str = classification_report(y_true=truth_y, y_pred=result_y,target_names=['nomarl','anomaly'])
        temp_f1 = f1_score(y_pred=result_y, y_true=truth_y, average='macro')
        LOGGER.info(temp_str)

        LOGGER.info(f'AFTER:')
        for epoch in range(6):
            for i, (X, y) in enumerate(tqdm(train_loader)):
                model.train()
                X = X.cuda()
                y = y.cuda()
                predict_y  = model(X)
                loss = criterion(predict_y,y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                del X,y
                gc.collect()        
                torch.cuda.empty_cache()

            result_y = []
            truth_y = []
            model.eval()
            with torch.no_grad():
                for X_, y_ in eval_loader:
                    X_ = X_.cuda()
                    output  = model(X_)
                    predict_y = output.argmax(axis=1)
                    result_y.append(predict_y.cpu().data.numpy().reshape(-1))
                    truth_y.append(y_.data.numpy().reshape(-1))
            result_y = np.concatenate(result_y)
            truth_y = np.concatenate(truth_y)
            temp_str = classification_report(y_true=truth_y, y_pred=result_y,target_names=['nomarl','anomaly'])
            temp_f1 = f1_score(y_pred=result_y, y_true=truth_y, average='macro')
            LOGGER.info(temp_str)

        LOGGER.info(f'-------------------')





