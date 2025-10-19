import pybgpstream
import pandas as pd
import json
from tqdm import tqdm

events = pd.read_csv('./events_data/anomalous event.csv')
begin_minute = 120
until_minute = 60
window_size = 20
total_num = events.shape[0]
all_features = pd.DataFrame()
label_dic = {'normal':0,'Prefix Hijack':1,'Route Leak':2,'Outage':3,'Path Hijack':4,'Legitimate Route Hijack':5}
for i in tqdm(range(total_num)):
    VICTIM_AS = str(events['VICTIM_AS'].iloc[i])
    Event_Type = events['TYPE'].iloc[i]
    label = label_dic[Event_Type]
    timestamp = str(events['TIMESTAMP'].iloc[i])
    json_file_path = './'+Event_Type+'_'+str(label)+'_'+VICTIM_AS+'_'+timestamp+'.json'
    begin_timestamp = events['TIMESTAMP'].iloc[i] - begin_minute * 60
    until_timestamp = events['TIMESTAMP'].iloc[i] + until_minute * 60
    begin_time = str(pd.to_datetime(begin_timestamp, unit='s'))
    until_time = str(pd.to_datetime(until_timestamp, unit='s'))
    file_list = []
    Announced_Prefix = set()
    stream = pybgpstream.BGPStream(
        from_time=begin_time, until_time=until_time,
        collectors=["rrc00", 'rrc01', 'rrc02', 'rrc03', 'rrc04', 'rrc05'
            , 'rrc06', 'rrc07', 'rrc08', 'rrc09', 'rrc10', 'rrc11'
            , 'rrc12', 'rrc13', 'rrc14', 'rrc15', 'rrc16', 'rrc18'
            , 'rrc19', 'rrc20', 'rrc21', 'rrc22', 'rrc23'],
        record_type="updates",  
        filter='ipversion 4'
    )
    now_time_begin = begin_timestamp
    now_time_end = now_time_begin + window_size


    for rec in stream.records():
        for elem in rec:
            pfx = elem.fields["prefix"]
            if (elem.type == 'A'):
                as_path = elem.fields["as-path"].split(" ")
                as_path_length = len(as_path)
                if as_path_length>0:
                    origin_as = as_path[-1]
                    if origin_as == VICTIM_AS:
                        tmp = {}
                        tmp['time'] = elem.time
                        tmp['pfx'] = elem.fields["prefix"]
                        tmp['type'] = elem.type 
                        tmp['as-path'] = elem.fields["as-path"]
                        if pfx not in Announced_Prefix:
                            Announced_Prefix.add(pfx)
                        file_list.append(tmp)

                    else:
                        if pfx in Announced_Prefix:
                            tmp = {}
                            tmp['time'] = elem.time
                            tmp['pfx'] = elem.fields["prefix"]
                            tmp['type'] = elem.type 
                            tmp['as-path'] = elem.fields["as-path"]
                            file_list.append(tmp)

            elif elem.type == 'W':
                if pfx in Announced_Prefix:
                    tmp = {}
                    tmp['time'] = elem.time
                    tmp['pfx'] = elem.fields["prefix"]
                    tmp['type'] = elem.type 
                    file_list.append(tmp)
    
    
    with open(json_file_path, 'w') as json_file:
        json.dump(file_list, json_file, indent=2)
  


