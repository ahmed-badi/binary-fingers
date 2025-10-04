import cv2
import mediapipe as mp
import math

# Initialisation de MediaPipe pour la detection de la main
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=2)
mp_draw = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    """Calcule l'angle entre trois points"""
    # Vecteur ba
    ba = [a[0] - b[0], a[1] - b[1]]
    # Vecteur bc
    bc = [c[0] - b[0], c[1] - b[1]]
    
    # Produit scalaire
    dot_product = ba[0] * bc[0] + ba[1] * bc[1]
    
    # Magnitudes
    magnitude_ba = math.sqrt(ba[0]**2 + ba[1]**2)
    magnitude_bc = math.sqrt(bc[0]**2 + bc[1]**2)
    
    # Éviter division par zéro
    if magnitude_ba == 0 or magnitude_bc == 0:
        return 0
    
    # Cosinus de l'angle
    cos_angle = dot_product / (magnitude_ba * magnitude_bc)
    
    # S'assurer que cos_angle est dans [-1, 1]
    cos_angle = max(-1, min(1, cos_angle))
    
    # Angle en degrés
    angle = math.degrees(math.acos(cos_angle))
    return angle

def binary_to_decimal(binary_list):
    """Convertit une liste binaire en nombre décimal"""
    decimal = 0
    for i, bit in enumerate(reversed(binary_list)):
        decimal += bit * (2 ** i)
    return decimal

def get_finger_states(lm_list, handedness):
    """Retourne l'état de chaque doigt (1=levé, 0=baissé) dans l'ordre : pouce, index, majeur, annulaire, auriculaire"""
    finger_states = [0, 0, 0, 0, 0]  # [pouce, index, majeur, annulaire, auriculaire]
    
    if not lm_list:
        return finger_states
    
    # Détection du pouce avec angle
    thumb_mcp = lm_list[2]   # Base du pouce
    thumb_ip = lm_list[3]    # Articulation du pouce
    thumb_tip = lm_list[4]   # Bout du pouce
    
    # Calculer l'angle du pouce
    thumb_angle = calculate_angle(thumb_mcp, thumb_ip, thumb_tip)
    
    # Le pouce est levé si l'angle est suffisamment grand
    if thumb_angle > 120:
        finger_states[0] = 1
    
    # Autres doigts (index, majeur, annulaire, auriculaire)
    finger_tips = [8, 12, 16, 20]  # IDs des bouts des doigts
    for i, tip_id in enumerate(finger_tips):
        if lm_list[tip_id][1] < lm_list[tip_id - 2][1]:  # Bout plus haut que l'articulation
            finger_states[i + 1] = 1
    
    return finger_states

# Ouvrir le webcam 
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Erreur : Impossible d'ouvrir la webcam.")
    exit()
    
# Boucle de capture d'images
while True:
    ret, frame = cap.read()
    if not ret:
        print("Erreur : Erreur de la lecture de la frame.")
        break
    
    # inverser l'image horizontalement pour un effet miroir
    frame = cv2.flip(frame, 1)
    
    # conversion BGR en RGB pour MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Traitement avec MediaPipe pour la détection des mains
    results = hands.process(rgb_frame)
    
    # Variables pour stocker les résultats
    left_binary = []
    right_binary = []
    left_decimal = 0
    right_decimal = 0
    
    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness_data in zip(results.multi_hand_landmarks, results.multi_handedness):
            
            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, _ = frame.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((cx, cy))
            
            handedness = handedness_data.classification[0].label  # 'Right' ou 'Left'
            
            # Obtenir l'état des doigts pour cette main
            finger_states = get_finger_states(lm_list, handedness)
            
            # Stocker selon la main
            if handedness == 'Left':
                left_binary = finger_states
                left_decimal = binary_to_decimal(finger_states)
            else:  # Right
                right_binary = finger_states
                right_decimal = binary_to_decimal(finger_states)
            
            # Dessiner les landmarks
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    
    # Calcul du nombre total (main gauche = poids fort, main droite = poids faible)
    total_binary = left_binary + right_binary  # Concaténation
    total_decimal = left_decimal * 32 + right_decimal  # Main gauche * 2^5 + main droite
    
    # Affichage des informations
    y_offset = 30
    
    # Affichage pour la main gauche
    if left_binary:
        binary_str = ''.join(map(str, left_binary))
        cv2.putText(frame, f'Main Gauche: {binary_str} = {left_decimal}', 
                    (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        y_offset += 35
    
    # Affichage pour la main droite
    if right_binary:
        binary_str = ''.join(map(str, right_binary))
        cv2.putText(frame, f'Main Droite: {binary_str} = {right_decimal}', 
                    (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y_offset += 35
    
    # Affichage du total (si les deux mains sont détectées)
    if left_binary and right_binary:
        total_binary_str = ''.join(map(str, total_binary))
        cv2.putText(frame, f'Total: {total_binary_str} = {total_decimal}', 
                    (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        y_offset += 40
    
    # Instructions
    cv2.putText(frame, 'Ordre: Pouce-Index-Majeur-Annulaire-Auriculaire', 
                (20, frame.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, 'Leve = 1, Baisse = 0', 
                (20, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, 'Appuyer sur Q pour quitter', 
                (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Afficher la frame
    cv2.imshow("Calculateur Binaire avec les Doigts", frame)
    
    # Si la touche 'q' est pressée, quitter la boucle
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Libération des ressources
cap.release()
cv2.destroyAllWindows()
print("Calculateur fermé.")
exit(0)