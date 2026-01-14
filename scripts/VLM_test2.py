# #!/usr/bin/env python3
# import rospy
# import torch
# from sensor_msgs.msg import Image as ROSImage
# from std_msgs.msg import String
# from cv_bridge import CvBridge, CvBridgeError
# import cv2
# from PIL import Image
# from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
# from qwen_vl_utils import process_vision_info

# # ================= 設定エリア =================
# MODEL_PATH = "Qwen/Qwen2-VL-2B-Instruct"
# DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# # ============================================

# class ObstacleDetector:
#     def __init__(self):
#         rospy.init_node('qwen_obstacle_detector', anonymous=True)
        
#         rospy.loginfo(f"Loading model: {MODEL_PATH}...")
#         self.model = Qwen2VLForConditionalGeneration.from_pretrained(
#             MODEL_PATH, torch_dtype=DTYPE, device_map="auto"
#         )
#         self.processor = AutoProcessor.from_pretrained(MODEL_PATH, min_pixels=256*256, max_pixels=1024*1024)
#         self.bridge = CvBridge()
#         self.pub = rospy.Publisher('/vlm/obstacle_check', String, queue_size=10)
#         self.sub = rospy.Subscriber("/camera_center/image_raw", ROSImage, self.image_callback, queue_size=1)
        
#         self.last_processed = rospy.Time.now()
#         rospy.loginfo("Model loaded. Ready.")

#     def image_callback(self, msg):
#         now = rospy.Time.now()
#         if (now - self.last_processed).to_sec() < 1.0:
#             return
#         self.last_processed = now

#         try:
#             cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
#         except CvBridgeError as e:
#             rospy.logerr(f"cv_bridge error: {e}")
#             return

#         rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
#         pil_image = Image.fromarray(rgb_image)

#         # ========================================================
#         # プロンプト修正: 具体名を排除し、「床の平坦性」で異常検知を行う
#         # ========================================================
#         prompt_text = """
#         <image>
#         画像の【床（地面）】の状態を詳細に検査してください。

#         【判定タスク】
#         この床は、端から端まで完全に「平ら（Flat）」で「何もない（Empty）」状態ですか？
#         それとも、床の上に「何か立体的な物」が置かれていますか？

#         【ルール】
#         1. 「壁」「窓」「天井」は無視してください。床の上だけを見てください。
#         2. 物体の名前や色は問いません。「床から出っ張っている立体物」があれば、それはすべて異物です。
#         3. どんなに単純な形（例えばテクスチャのない立方体）であっても、床の上に凸状に存在すれば「異物」です。

#         回答フォーマット：
#         状態：(床にある物の見た目。「なし」または物体の形状説明)
#         判定：(異物があれば「はい」、完全に平らなら「いいえ」)
#         """
        
#         messages = [
#             {
#                 "role": "user",
#                 "content": [
#                     {"type": "image", "image": pil_image},
#                     {"type": "text", "text": prompt_text},
#                 ],
#             }
#         ]

#         text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#         image_inputs, video_inputs = process_vision_info(messages)
#         inputs = self.processor(
#             text=[text],
#             images=image_inputs,
#             videos=video_inputs,
#             padding=True,
#             return_tensors="pt",
#         )
#         inputs = inputs.to(DEVICE)

#         with torch.no_grad():
#             generated_ids = self.model.generate(**inputs, max_new_tokens=128)
#             generated_ids_trimmed = [
#                 out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
#             ]
#             output_text = self.processor.batch_decode(
#                 generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
#             )[0]

#         # === 判定ロジック ===
#         response = output_text.strip()
        
#         # モデルの判定を取得
#         is_obstacle_by_model = ("判定：はい" in response or "判定: はい" in response)

#         # === 重要な修正: 「説明」と「判定」の食い違いを補正 ===
#         # モデルが「物体はある」と説明しているのに、判定で「いいえ（通れるから）」とするケースを防ぐ
        
#         # 「状態：」の部分を取得
#         detected_desc = ""
#         if "状態：" in response:
#             detected_desc = response.split("状態：")[1].split("\n")[0].strip()
        
#         # 安全ワードリスト（これら以外が書かれていたら、それは「何かがある」ということ）
#         safe_words = ["なし", "無し", "平ら", "何もない", "床のみ", "床", "Empty", "None", "Flat"]
        
#         is_actually_something_there = True
#         # 説明文が安全ワードのいずれかと完全一致、または含まれるなら「何もない」
#         for safe in safe_words:
#             if safe == detected_desc or (len(detected_desc) < 10 and safe in detected_desc):
#                 is_actually_something_there = False
#                 break
        
#         # 最終判定：モデルが「はい」と言った OR 説明文に「何か」が含まれている
#         final_decision = is_obstacle_by_model or is_actually_something_there

#         # === 結果出力 ===
#         clean_response = response.replace("\n", " | ")
#         if final_decision:
#             result_str = "はい"
#             rospy.loginfo(f"🔴 DETECTED: {clean_response}")
#         else:
#             result_str = "いいえ"
#             rospy.loginfo(f"🟢 CLEAR: {clean_response}")

#         self.pub.publish(result_str)

# if __name__ == '__main__':
#     try:
#         ObstacleDetector()
#         rospy.spin()
#     except rospy.ROSInterruptException:
#         pass

#!/usr/bin/env python3
import rospy
import torch
from sensor_msgs.msg import Image as ROSImage
from std_msgs.msg import String
from cv_bridge import CvBridge, CvBridgeError
import cv2
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# ================= 設定エリア =================
MODEL_PATH = "Qwen/Qwen2-VL-2B-Instruct"
# GPUメモリに合わせてデータ型を自動選択
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ============================================

class ObstacleDetector:
    def __init__(self):
        rospy.init_node('qwen_cone_detector', anonymous=True)
        
        rospy.loginfo(f"Loading model: {MODEL_PATH}...")
        # モデルのロード
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_PATH, torch_dtype=DTYPE, device_map="auto"
        )
        # プロセッサのロード (画像サイズ制限)
        self.processor = AutoProcessor.from_pretrained(MODEL_PATH, min_pixels=256*256, max_pixels=1024*1024)
        
        self.bridge = CvBridge()
        
        # 結果配信用のパブリッシャー
        self.pub = rospy.Publisher('/vlm/obstacle_check', String, queue_size=10)
        
        # 画像サブスクライバー
        self.sub = rospy.Subscriber("/camera_center/image_raw", ROSImage, self.image_callback, queue_size=1)
        
        self.last_processed = rospy.Time.now()
        rospy.loginfo("Model loaded. Ready to detect Cones and Barricades.")

    def image_callback(self, msg):
        # 処理負荷軽減のため、約1.0秒間隔で実行
        now = rospy.Time.now()
        if (now - self.last_processed).to_sec() < 1.0:
            return
        self.last_processed = now

        # 1. 画像変換 (ROS -> OpenCV -> PIL)
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except CvBridgeError as e:
            rospy.logerr(f"cv_bridge error: {e}")
            return

        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)

        # ========================================================
        # バリケード・コーン検知用プロンプト
        # 「警告色」と「特定の形状」に注目させる
        # ========================================================
        # prompt_text = """
        # <image>
        # 画像の【床の上】を見てください。
        # ロボットの進行を妨げる「通行止めの標識」や「障害物」は置かれていますか？

        # 【探すべき対象（ターゲット）】
        # 以下の特徴を持つ物体があるか、厳重にチェックしてください：
        # 1. **カラーコーン** 
        # 2. **バリケード** 
        # 3. **看板** 
        # 4. その他、赤色や黄色で目立つ「警告用」の物体

        # 【判定ルール】
        # - 上記のような物体が床に置かれていれば、すべて「はい（障害物あり）」と答えてください。
        # - 壁やドア、普通の家具しか見当たらない場合は「いいえ」と答えてください。

        # 回答フォーマット：
        # 検出物体：(見つけた物体の名前と色。なければ「なし」)
        # 判定：(ターゲットがあれば「はい」、なければ「いいえ」)
        # """
        prompt_text = "障害物はありますか？ある場合は、「はい」ない場合は「いいえ」と答えて"
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        # 2. 推論実行
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(DEVICE)

        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=128)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

        # === 判定ロジック (ターゲット検知特化) ===
        response = output_text.strip()
        
        # 1. モデルの判定
        is_obstacle = ("判定：はい" in response or "判定: はい" in response)

        # 2. キーワードによるブースト (色の特徴を拾う)
        # モデルが「いいえ」と言っても、明らかに「コーン」や「バリケード」の単語が出たら検知扱いにする
        target_keywords = [
            "コーン", "cone", "バリケード", "barricade", "柵", "fence",
            "看板", "sign", "通行止め", "立入禁止",
            "赤", "red", "黄", "yellow", "オレンジ", "orange", "縞", "stripe"
        ]
        
        # 「検出物体」の行を取得
        detected_part = response.split("判定")[0]
        
        # 「なし」と書かれていなければチェック
        if "なし" not in detected_part and "None" not in detected_part:
            for word in target_keywords:
                if word in detected_part:
                    is_obstacle = True
                    rospy.loginfo(f"Keyword Boost: Found '{word}'")
                    break

        # === 結果出力 ===
        clean_response = response.replace("\n", " | ")
        if is_obstacle:
            result_str = "はい"
            rospy.loginfo(f" BLOCKED: {clean_response}") # バリケードなので停止アイコン
        else:
            result_str = "いいえ"
            rospy.loginfo(f" CLEAR: {clean_response}")

        self.pub.publish(result_str)

if __name__ == '__main__':
    try:
        ObstacleDetector()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass