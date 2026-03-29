import cv2
import pickle
import numpy as np
import mediapipe as mp
import time

model_dict=pickle.load(open('./model','rb'))
model=model_dict['model']
label_dict={0:'A',1:'B',2:'L'}

mpHands=mp.solutions.hands
hands=mpHands.Hands(max_num_hands=2)
ptime =0
ctime =0

cap=cv2.VideoCapture(0)

while True:
    data_aux=[]
    x_=[]
    y_=[]
    ret,frame=cap.read()
    h, w, c = frame.shape

    frame = cv2.flip(frame, 1)
    imgrgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    result=hands.process(imgrgb)
    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            
           mp.solutions.drawing_utils.draw_landmarks(frame, handLms, mpHands.HAND_CONNECTIONS, mp.solutions.drawing_utils.DrawingSpec(color=(3, 252, 244), thickness=2, circle_radius=2),
            mp.solutions.drawing_utils.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)) 
           hands_detected= result.multi_hand_landmarks[:2]
        for hand_landmarks in result.multi_hand_landmarks:
               
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    x_.append(x)
                    y_.append(y)
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    data_aux.append(x - min(x_))
                    data_aux.append(y - min(y_))
        if len(hands_detected) == 1:
         data_aux.extend([0.0] * 42)
        x1=int(min(x_)*h)-50
        y1=int(min(y_)*w)-100
        x2=int(max(x_)*h)+150
        y2=int(max(y_)*w)      
        prediction=model.predict([np.asarray(data_aux)])
        pre_char=label_dict[int(prediction[0])]
        print(pre_char)
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,0),3)
        cv2.putText(frame,str(pre_char),(x1,y1),cv2.FONT_HERSHEY_PLAIN,3,(255,0,255),3)
    
    if not ret:
        break
    
    ctime=time.time()
    fps=1/(ctime-ptime)
    ptime=ctime
    cv2.putText(frame,str(int(fps)),(10,70),cv2.FONT_HERSHEY_PLAIN,3,(255,0,255),3)
    cv2.imshow("Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()

