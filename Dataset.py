from torch.utils import data
import torch
import os
import pandas as pd
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
class BGP_Dataset(data.Dataset):
    def __init__(self,data_X,data_Y):
        self.data_X = data_X
        self.data_Y = data_Y
        self.input_size = self.data_X.shape[-1]
    def __len__(self):
        return len(self.data_X)
    def __getitem__(self, index):
        return self.data_X[index],self.data_Y[index]
class BGP_Dataset_Loader(object):
    def __init__(self, WINDOW_SIZE,Multi_Classification = False,Public_Test = False,Baseline_Feature = False):
        self.WINDOW_SIZE = WINDOW_SIZE
        self.Multi_Classification = Multi_Classification
        self.Baseline_Feature = Baseline_Feature
        if Public_Test:
            self.__loadPublicDataSet()
        else:
            self.__loadDataSet()
    def get_dataset(self,type):
        if type == 'train':
            return BGP_Dataset(self.train_X,self.train_Y)
        elif type == 'test':
            return BGP_Dataset(self.test_X,self.test_Y)
        elif type == 'valid':
            return BGP_Dataset(self.valid_X,self.valid_Y)
    
    def get_test_dataset(self,type):
        A_X = torch.tensor(self.A[0],dtype=torch.float32)
        A_Y = torch.tensor(self.A[1],dtype=torch.int64)
        B_X = torch.tensor(self.B[0],dtype=torch.float32)
        B_Y = torch.tensor(self.B[1],dtype=torch.int64)
        C_X = torch.tensor(self.C[0],dtype=torch.float32)
        C_Y = torch.tensor(self.C[1],dtype=torch.int64)
        D_X = torch.tensor(self.D[0],dtype=torch.float32)
        D_Y = torch.tensor(self.D[1],dtype=torch.int64)
        if type == 'A':
            train_X = torch.cat([B_X,C_X,D_X],dim = 0)
            test_X = A_X
            train_Y = torch.cat([B_Y,C_Y,D_Y],dim = 0)
            test_Y = A_Y
        elif type == 'B':
            train_X = torch.cat([A_X,C_X,D_X],dim = 0)
            test_X = B_X
            train_Y = torch.cat([A_Y,C_Y,D_Y],dim = 0)
            test_Y = B_Y
        elif type == 'C':
            train_X = torch.cat([B_X,A_X,D_X],dim = 0)
            test_X = C_X
            train_Y = torch.cat([B_Y,A_Y,D_Y],dim = 0)
            test_Y = C_Y
        elif type == 'D':
            train_X = torch.cat([B_X,C_X,A_X],dim = 0)
            test_X = D_X
            train_Y = torch.cat([B_Y,C_Y,A_Y],dim = 0)
            test_Y = D_Y
        elif type == 'ALL':
            train_X = torch.cat([A_X,B_X,C_X,D_X],dim = 0)
            train_Y = torch.cat([A_Y,B_Y,C_Y,D_Y],dim = 0)
            return BGP_Dataset(train_X,train_Y)


        return BGP_Dataset(train_X,train_Y),BGP_Dataset(test_X,test_Y)


    def __loadDataSet(self):
        Event_list = ['Prefix Hijack', 'Route Leak', 'Outage', 'Path Hijack', 'Legitimate Route Hijack']
        event_nums = [1, 2, 3, 4, 5]
        Anomaly_Step = [10,15,60,5,10]
        train_X = []
        valid_X = []
        test_X = []
        train_Y = []
        valid_Y = []
        test_Y = []


        for i in range(len(Event_list)):
            datasets_path = './bgp_data/anomaly/'+Event_list[i]+'/'
            label = event_nums[i]
            print(f'#####Load {label}: {Event_list[i]}#####')
            train_x,test_x,valid_x,train_y,test_y,valid_y=self.load_anomaly_dataset(Before_Window = self.WINDOW_SIZE-1,After_Window = 60,WINDOW_SIZE = self.WINDOW_SIZE,Multi_Classification = self.Multi_Classification,label=label,datasets_path=datasets_path,Anomaly_Time_Step = Anomaly_Step[i],Baseline_Feature = self.Baseline_Feature)
            train_X.append(torch.tensor(train_x,dtype=torch.float32))
            test_X.append(torch.tensor(test_x,dtype=torch.float32))
            valid_X.append(torch.tensor(valid_x,dtype=torch.float32))
            train_Y.append(torch.tensor(train_y,dtype=torch.int64))
            test_Y.append(torch.tensor(test_y,dtype=torch.int64))
            valid_Y.append(torch.tensor(valid_y,dtype=torch.int64))



        print(f'#####Load 0: Normal#####')
        if self.Multi_Classification:
            Normal_Time_Step = 10
        else:
            Normal_Time_Step = 3
        train_x,test_x,valid_x,train_y,test_y,valid_y = self.load_normal_dataset(Before_Window = 0,After_Window = 2700,WINDOW_SIZE = self.WINDOW_SIZE,Normal_Time_Step = Normal_Time_Step,Baseline_Feature = self.Baseline_Feature)
        train_X.append(torch.tensor(train_x,dtype=torch.float32))
        test_X.append(torch.tensor(test_x,dtype=torch.float32))
        valid_X.append(torch.tensor(valid_x,dtype=torch.float32))
        train_Y.append(torch.tensor(train_y,dtype=torch.int64))
        test_Y.append(torch.tensor(test_y,dtype=torch.int64))
        valid_Y.append(torch.tensor(valid_y,dtype=torch.int64))


        self.train_X = torch.cat(train_X, dim=0)
        self.test_X = torch.cat(test_X, dim=0)
        self.valid_X = torch.cat(valid_X, dim=0)
        self.train_Y = torch.cat(train_Y, dim=0)
        self.test_Y = torch.cat(test_Y, dim=0)
        self.valid_Y = torch.cat(valid_Y, dim=0)

    def __loadPublicDataSet(self):
        print(f'#####Load Public Data#####')
        self.A =  self.load_test_dataset(WINDOW_SIZE = self.WINDOW_SIZE,type = 'A')
        self.B =  self.load_test_dataset(WINDOW_SIZE = self.WINDOW_SIZE,type = 'B')
        self.C =  self.load_test_dataset(WINDOW_SIZE = self.WINDOW_SIZE,type = 'C')
        self.D =  self.load_test_dataset(WINDOW_SIZE = self.WINDOW_SIZE,type = 'D')

    def load_test_dataset(self,WINDOW_SIZE,type):
        if type == 'A':
            dataset_path = './bgp_data/public/Route Leak_2_9121_1103880000.csv'
            anomaly_length = 627*2
            step_normal = 1
            step_abnormal = 1
        elif type == 'B':
            dataset_path = './bgp_data/public/Route Leak_2_4761_1396463100.csv'
            anomaly_length = 150*2
            step_normal = 1
            step_abnormal = 1
        elif type == 'C':
            dataset_path = './bgp_data/public/Route Leak_2_4788_1434098580.csv'
            anomaly_length = 182*2
            step_normal = 1
            step_abnormal = 1
        elif type == 'D':
            dataset_path = './bgp_data/public/Route Leak_2_200759_1461345000.csv'
            anomaly_length = 115*2
            step_normal = 1
            step_abnormal = 1


        df = pd.DataFrame()
        temp = pd.read_csv(dataset_path)
        df = df.append(temp.iloc[360-WINDOW_SIZE+1:360+min(anomaly_length,200)])
        event_x = df.values



        length = len(event_x) - WINDOW_SIZE+1
        tempx = event_x[0:WINDOW_SIZE, :]
        tempx = tempx[np.newaxis, :]
        temp_X = tempx
        temp_Y = [1]
        for step in range(1, length,step_abnormal):
            now = step
            tempx = event_x[now:now + WINDOW_SIZE, :]
            tempx = tempx[np.newaxis, :]
            temp_X = np.concatenate((temp_X, tempx), axis=0)
            temp_Y.append(1)
        X_all = temp_X
        Y_all = temp_Y
        df = pd.DataFrame()
        temp = pd.read_csv(dataset_path)
        df = df.append(temp.iloc[360-WINDOW_SIZE+1-100:360])
        df = df.append(temp.iloc[360+anomaly_length-WINDOW_SIZE:360+anomaly_length+50])

        event_x = df.values
        length = len(event_x) - WINDOW_SIZE+1
        tempx = event_x[0:WINDOW_SIZE, :]
        tempx = tempx[np.newaxis, :]
        temp_X = tempx
        temp_Y = [0]
        for step in range(1, length,step_normal):
            now = step
            tempx = event_x[now:now + WINDOW_SIZE, :]
            tempx = tempx[np.newaxis, :]
            temp_X = np.concatenate((temp_X, tempx), axis=0)
            temp_Y.append(0)
        X_all = np.concatenate((X_all,temp_X),axis = 0)
        Y_all.extend(temp_Y)

        return (X_all,Y_all)
    


    def load_anomaly_dataset(self,Before_Window,After_Window,WINDOW_SIZE,Multi_Classification,label,datasets_path,Anomaly_Time_Step,Baseline_Feature):
        anomaly_file_list = os.listdir(datasets_path)
        print(f'Event Number: {len(anomaly_file_list)}')
        Hijack_Window = (Before_Window + After_Window + 1)


        df = pd.DataFrame()
        event_y = []
        for data_file in tqdm(anomaly_file_list):
            temp = pd.read_csv(datasets_path + data_file)
            if len(temp) < 240 + After_Window+1:
                continue
            df = df.append(temp.iloc[240 - Before_Window:240 + After_Window+1])
            if Multi_Classification:
                event_y.append(label)
            else:
                event_y.append(1)
        hijack_event_len = df.shape[0]
        if Baseline_Feature:
            event_x = df[['announce_num','withdraw_num','duplicate_ann_num','peer_num','prefix_num']].values
        else:
            event_x = df.values
        num = (int)(len(event_x) / Hijack_Window)
        Y = []
        for event in tqdm(range(0, num)):
            bottom = event * Hijack_Window

            if bottom == 0:
                tempx = event_x[bottom:bottom + Hijack_Window, :]
                tempx = tempx[np.newaxis, :]
                X = tempx
                Y.append(event_y[event])
            else:
                tempx = event_x[bottom:bottom +Hijack_Window, :]
                tempx = tempx[np.newaxis, :]
                X = np.concatenate((X, tempx), axis=0)
                Y.append(event_y[event])
        length = Hijack_Window - WINDOW_SIZE+1
        for event in tqdm(range(X.shape[0])):
            event_X = X[event]
            if event == 0:
                tempx = event_X[0:WINDOW_SIZE, :]
                tempx = tempx[np.newaxis, :]
                temp_X = tempx
                temp_Y = [Y[event]]
                for step in range(1, length, Anomaly_Time_Step):
                    now = step
                    tempx = event_X[now:now + WINDOW_SIZE, :]
                    tempx = tempx[np.newaxis, :]
                    temp_X = np.concatenate((temp_X, tempx), axis=0)
                    temp_Y.append(Y[event])
                X_ = temp_X
                Y_ = temp_Y
            else:
                tempx = event_X[0:WINDOW_SIZE, :]
                tempx = tempx[np.newaxis, :]
                temp_X = tempx
                temp_Y = [Y[event]]
                for step in range(1, length,Anomaly_Time_Step):
                    now = step
                    tempx = event_X[now:now + WINDOW_SIZE, :]
                    tempx = tempx[np.newaxis, :]
                    temp_X = np.concatenate((temp_X, tempx), axis=0)
                    temp_Y.append(Y[event])
                X_ = np.concatenate((X_, temp_X), axis=0)
                Y_.extend(temp_Y)
        print(f'There are {len(Y_)} pieces of data in total')
        train_valid_X, test_X, train_valid_Y, test_Y = train_test_split(X_, Y_, test_size=0.2,random_state=42)
        train_X, valid_X, train_Y, valid_Y = train_test_split(train_valid_X, train_valid_Y, test_size=0.25,random_state=42)
        return train_X,test_X,valid_X,train_Y,test_Y,valid_Y




    def load_normal_dataset(self,Before_Window,After_Window,WINDOW_SIZE,Normal_Time_Step,Baseline_Feature):
        datasets_path = './bgp_data/normal/'
        normal_file_list = os.listdir(datasets_path)
        Normal_Window = Before_Window + After_Window + 1

        df = pd.DataFrame()
        for data_file in tqdm(normal_file_list):
            temp = pd.read_csv(datasets_path + data_file)

            if len(temp) < 240 + After_Window+1:
                    continue
            df = df.append(temp.iloc[240 - Before_Window:240 + After_Window+1])

        if Baseline_Feature:
            event_x = df[['announce_num','withdraw_num','duplicate_ann_num','peer_num','prefix_num']].values
        else:
            event_x = df.values

        num = (int)(len(event_x) / Normal_Window)
        Y = []
        for event in tqdm(range(0, num, 1)):
            bottom = event * Normal_Window

            if bottom == 0:
                tempx = event_x[bottom:bottom + Normal_Window, :]
                tempx = tempx[np.newaxis, :]
                X = tempx
                Y.append(0)
            else:
                tempx = event_x[bottom:bottom +Normal_Window, :]
                tempx = tempx[np.newaxis, :]
                X = np.concatenate((X, tempx), axis=0)
                Y.append(0)
        length = Normal_Window - WINDOW_SIZE+1
        for event in range(X.shape[0]):
            event_X = X[event]
            if event == 0:
                tempx = event_X[0:WINDOW_SIZE, :]
                tempx = tempx[np.newaxis, :]
                temp_X = tempx
                temp_Y = [Y[event]]
                for step in range(1, length,Normal_Time_Step):
                    now = step
                    tempx = event_X[now:now + WINDOW_SIZE, :]
                    tempx = tempx[np.newaxis, :]
                    temp_X = np.concatenate((temp_X, tempx), axis=0)
                    temp_Y.append(Y[event])
                X_ = temp_X
                Y_ = temp_Y
            else:
                tempx = event_X[0:WINDOW_SIZE, :]
                tempx = tempx[np.newaxis, :]
                temp_X = tempx
                temp_Y = [Y[event]]
                for step in range(1, length,Normal_Time_Step):
                    now = step
                    tempx = event_X[now:now + WINDOW_SIZE, :]
                    tempx = tempx[np.newaxis, :]
                    temp_X = np.concatenate((temp_X, tempx), axis=0)
                    temp_Y.append(Y[event])
                X_ = np.concatenate((X_, temp_X), axis=0)
                Y_.extend(temp_Y)
        print(f'There are {len(Y_)} pieces of data in total')
        train_valid_X, test_X, train_valid_Y, test_Y = train_test_split(X_, Y_, test_size=0.2,random_state=42)
        train_X, valid_X, train_Y, valid_Y = train_test_split(train_valid_X, train_valid_Y, test_size=0.25,random_state=42)
        return train_X,test_X,valid_X,train_Y,test_Y,valid_Y
