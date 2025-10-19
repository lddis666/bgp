# BGP-Sherlock: A Study in BGP Anomaly Detection with Long-Term Perceptiveness of the Transformer

## Abstract
The Border Gateway Protocol (BGP), due to its "rough consensus" based design, has potential vulnerabilities in dealing with security threats, configuration errors, and various attacks. Meanwhile, deep learning techniques have been widely used to analyze complex network traffic patterns with high applicability and effectiveness, and several deep learning models such as LSTM are applied to BGP anomaly detection for their strength in time series data modeling. These models, however, can only handle sequences of limited length with relatively modest feature extraction, for over long historical traffic information often leads to performance degradation. In order to address such kind of sensitivity to the input traffic history length, we try to apply the Transformer architecture to anomaly detection to take advantage of its handling long-term dependencies. 

As a case study to explore the potential of the Transformer, firstly, we propose a deep learning model, called BGP-Sherlock, to improve the modular structure of the Transformer architecture based on the multi-scale characteristics of BGP traffic sequences, which enables it to capture and learn complex sequential patterns. Secondly, to address the issue of insufficient data, we construct a large-scale BGP anomaly detection dataset and conduct visual analysis and noise reduction. And thirdly, we fine-tune and improve the trained BGP-Sherlock model based on public anomaly events. The results demonstrate that BGP-Sherlock is adaptive to handling long time series, and can outperform existing mainstream models with consistent performance across various network environments. BGP-Sherlock may help to reveal the significant potential of the Transformer architecture in BGP anomaly analysis as well as other network traffic analysis tasks.

## Install

```
pip install -r requirements.txt
```
Note: For install ```bgpstream```, please follow instructions on https://bgpstream.caida.org/download

## Useage
We provide relevant documents such as raw data, data processing, and model training in the paper.

### Data
```events_data``` folder contains relevant event information.

```get_data.py``` can help obtain BGP UPDATE messages based on event information.

```data_process.ipynb``` is used to construct features based on BGP UPDATE messages.

```data_analysis.ipynb``` is used to visualize and analyze data.

```bgp_data``` folder contains constructed feature data.

### Train and Fine-Tune
We adopt a modular approach to writing code, which consists of five files: ```Main.py```, ```Model.py```, ```Train.py```, ```Train_Baseline.py``` and ```Dataset.py```. 

```Main.py``` is main program, where you can change hyper-parameters and then training or fine-tuning.

#### Train
run ```python Main.py train --model MODEL_NAME``` to perform training, where MODEL_NAME should be one of LSTM, SA_LSTM and BGP-Sherlock. And Multi_Classification and Baseline_Feature are optional parameters.

run ```python Main.py train_baseline``` to perform training for baseline models such as SVM or Random Forest.

#### Fine-Tune
run ```python Main.py fine-tune --path WEIGHTS_PATH``` to perform training, where WEIGHTS_PATH is the path for storing weights of the model.

