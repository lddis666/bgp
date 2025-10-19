from Dataset import BGP_Dataset_Loader
from sklearn.svm import SVC
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report

def Train_Baseline(LOGGER):
    bgp_dataset_loader = BGP_Dataset_Loader(WINDOW_SIZE = 60)
    train_data_X = bgp_dataset_loader.get_dataset('train').data_X
    train_data_y = bgp_dataset_loader.get_dataset('train').data_Y
    test_data_X = bgp_dataset_loader.get_dataset('test').data_X
    test_data_y = bgp_dataset_loader.get_dataset('test').data_Y
    input_size = bgp_dataset_loader.get_dataset('train').input_size
    train_data_x_one = train_data_X[:,-1,:]
    test_data_x_one = test_data_X[:,-1,:]
    train_data_x = train_data_X.reshape (-1,input_size*60)
    test_data_x = test_data_X.reshape (-1,input_size*60)

    LOGGER.info('--BEGIN TRAINING--')
    LOGGER.info('----SVM----')
    LOGGER.info('------Snapshot------')
    


    svm_classifier_one = SVC(kernel='rbf',C = 10) 
    svm_classifier_one.fit(train_data_x_one,train_data_y)



    y_pred = svm_classifier_one.predict(test_data_x_one)
    temp_f1 = f1_score(y_pred=y_pred, y_true=test_data_y, average='macro')
    temp_str = classification_report(y_true=test_data_y, y_pred=y_pred,target_names=['nomarl','anomaly'])
    LOGGER.info(temp_str)


    LOGGER.info('------Sequence------')
    svm_classifier = SVC(kernel='rbf',C = 10)
    svm_classifier.fit(train_data_x,train_data_y)
    y_pred = svm_classifier.predict(test_data_x)
    temp_f1 = f1_score(y_pred=y_pred, y_true=test_data_y, average='macro')
    temp_str = classification_report(y_true=test_data_y, y_pred=y_pred,target_names=['nomarl','anomaly'])

    LOGGER.info(temp_str)


    LOGGER.info('----Random Forest----')
    LOGGER.info('------Snapshot------')
    rf_classifier_one = RandomForestClassifier(bootstrap=True,random_state=42)
    rf_classifier_one.fit(train_data_x_one,train_data_y)



    y_pred = rf_classifier_one.predict(test_data_x_one)
    temp_f1 = f1_score(y_pred=y_pred, y_true=test_data_y, average='macro')
    temp_str = classification_report(y_true=test_data_y, y_pred=y_pred,target_names=['nomarl','anomaly'])

    LOGGER.info(temp_str)


    LOGGER.info('------Sequence------')
    rf_classifier = RandomForestClassifier(bootstrap=False,random_state=42,n_estimators=10)
    rf_classifier.fit(train_data_x,train_data_y)
    y_pred = rf_classifier.predict(test_data_x)
    temp_f1 = f1_score(y_pred=y_pred, y_true=test_data_y, average='macro')
    temp_str = classification_report(y_true=test_data_y, y_pred=y_pred,target_names=['nomarl','anomaly'])

    LOGGER.info(temp_str)