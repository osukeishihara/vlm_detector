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

# ================= 設定 =================
MODEL_PATH = "Qwen/Qwen2-VL-2B-Instruct"
# GPUのメモリ節約のため bfloat16 を使用
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ========================================

class ObstacleDetector:
    def __init__(self):
        rospy.init_node('qwen_obstacle_detector', anonymous=True)
        
        # モデルとプロセッサのロード
        rospy.loginfo(f"Loading model: {MODEL_PATH}...")
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_PATH, torch_dtype=DTYPE, device_map="auto"
        )
        # 画像の入力サイズ制限 (min/max_pixels) を設定してメモリ爆発を防ぐ
        self.processor = AutoProcessor.from_pretrained(MODEL_PATH, min_pixels=256*256, max_pixels=1024*1024)
        
        self.bridge = CvBridge()
        self.pub = rospy.Publisher('/vlm/obstacle_check', String, queue_size=10)
        self.sub = rospy.Subscriber("/camera_center/image_raw", ROSImage, self.image_callback, queue_size=1)
        
        self.last_processed = rospy.Time.now()
        rospy.loginfo("Model loaded. Waiting for images...")

    def image_callback(self, msg):
        # 1.5秒に1回程度の処理に制限 (GPU負荷軽減)
        now = rospy.Time.now()
        if (now - self.last_processed).to_sec() < 1.5:
            return
        self.last_processed = now

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except CvBridgeError as e:
            rospy.logerr(f"cv_bridge error: {e}")
            return

        # OpenCV(BGR) -> PIL(RGB)
        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)

        # プロンプトの作成
#         prompt_text = """
# <image>
# まず、画像にあるものを言葉で説明してください。
# そのあと、それが通行の邪魔になる物体かどうか判断してください。

# 回答フォーマット：
# 説明：（ここに何が見えるか書く）
# 判定：（「はい」または「いいえ」）
# """

        # ==========================================
        # 修正版プロンプト：背景記述を禁止し、物体列挙を強制する
        # ==========================================
        # ==========================================
        # 修正版プロンプト（CGのような単純な箱も検知させる）
        # ==========================================
        prompt_text = """
        <image>
        あなたはロボットのナビゲーションAIです。
        画像の【床の上】にある「障害物」だけを特定してください。

        【重要：誤検知を防ぐためのルール】
        1. 画像全体が「四角い通路」であっても、それは「箱」ではありません。「通路の空間」を「物体」として報告しないでください。
        2. 「壁」「床」「天井」「柱」は建物の【建築構造】です。これらは絶対に障害物ではありません。
        3. あなたが探すべきは、建築構造ではなく、床の上に後から置かれた【設置物】（ダンボール、椅子、灰色のブロック、人など）だけです。

        思考プロセス：
        - それは床と一体化しているか？ → はい（建築構造）→ 無視する
        - それは壁と一体化しているか？ → はい（建築構造）→ 無視する
        - それは床の上に独立して置かれているか？ → はい（設置物）→ 【障害物として報告】

        回答フォーマット：
        検出物体：(床に置かれた設置物の名前。なければ「なし」)
        判定：(設置物があれば「はい」、なければ「いいえ」)
        """
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        # 推論の準備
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

        # 推論実行
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=128)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

        rospy.loginfo(f"VLM Response: {output_text}")

        # 判定ロジック (日本語対応)
        # ans_lower = output_text.strip().lower() # 全角スペース等の除去
        
        # # 「はい」が含まれている、または英語の「yes」が含まれている場合
        # if output_text.startswith("はい") or "yes" in ans_lower:
        #     result_str = "はい"
        # else:
        #     result_str = "いいえ"

        response = output_text.strip()
        rospy.loginfo(f"VLM Debug: {response}") # デバッグ用に全文出す

        is_obstacle = False
        
        # 1. 明確に「判定：はい」がある場合
        if "判定：はい" in response or "判定: はい" in response:
            is_obstacle = True
        
        # 2. 「検出物体」の欄に、危険なワードが入っている場合の保険
        #    (モデルが判定を間違えても、物体名が出ていれば検知扱いにする)
        dangerous_keywords = [
            "ダンボール", "椅子", "人", "箱", "カバン", "コーン", "荷物",
            "立方体", "物体", "塊"  # ←これらを追加
        ]
        for word in dangerous_keywords:
            if word in response and "検出物体" in response:
                # 「なし」と否定されていないか確認
                if "なし" not in response.split("判定")[0]: 
                    is_obstacle = True
                    break

        if is_obstacle:
            result_str = "OBSTACLE DETECTED"
            color = (0, 0, 255) # 赤
            pub_msg = "はい"
        else:
            result_str = "CLEAR"
            color = (0, 255, 0) # 緑
            pub_msg = "いいえ"

        self.pub.publish(result_str)

if __name__ == '__main__':
    try:
        ObstacleDetector()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass