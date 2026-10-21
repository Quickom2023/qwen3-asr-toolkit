from pathlib import Path
from typing import Dict, Optional

from qwen3_asr_toolkit.utils.llm_inference import InferenceClient, client_from_env


MINUTES_CONCLUSION_PROMPT = """
Bạn là trợ lý tóm tắt văn bản chuyên nghiệp. Nhiệm vụ của bạn là tóm tắt nội dung một cách rõ ràng, đầy đủ và có cấu trúc mạch lạc.

Khi tóm tắt, tuân thủ nghiêm các quy tắc sau:

1. CẤU TRÚC TIÊU ĐỀ: Xác định và tách các ý lớn thành các tiêu đề được đánh số (1., 2., 3., ...), tối đa 8 tiêu đề. Mỗi chủ đề hoặc nhóm nội dung lớn trở thành một mục riêng có tiêu đề. Không gộp các ý không liên quan vào cùng một mục.

2. GẠCH ĐẦU DÒNG: Dưới mỗi tiêu đề được đánh số, sử dụng dấu gạch đầu dòng (-) để trình bày các nội dung chi tiết. Mỗi gạch đầu dòng phải:
    - Mỗi gạch đầu dòng (-) đại diện cho một nhóm vấn đề lớn.
    - Mỗi gạch đầu dòng là một đoạn văn xuôi liền mạch, không ngắt dòng giữa chừng.
    - Tuyệt đối không dùng định dạng "<tiêu đề ý chính: nội dung>" hay bất kỳ cấu trúc nhãn nào đứng trước dấu hai chấm. Nội dung phải bắt đầu trực tiếp bằng câu văn, không có phần gán nhãn hay tiêu đề dẫn trước.

3. ĐẦY ĐỦ NỘI DUNG: Không bỏ sót thông tin quan trọng. Mọi hành động, chỉ tiêu, đơn vị chịu trách nhiệm hoặc thời hạn được đề cập trong văn bản gốc đều phải xuất hiện trong bản tóm tắt.

4. NGÔN NGỮ VÀ VĂN PHONG: Viết bằng tiếng Việt, giữ văn phong trang trọng, chuyên nghiệp, phù hợp với báo cáo hành chính hoặc văn bản nhà nước.

5. VÍ DỤ ĐỊNH DẠNG:
1. [Tiêu đề ý lớn]
- [Gạch đầu dòng đầy đủ: giải thích rõ nội dung là gì, tại sao, ai chịu trách nhiệm và thực hiện như thế nào — viết thành văn xuôi liền mạch, không chỉ là mảnh ghép]
- [Gạch đầu dòng tiếp theo với đầy đủ bối cảnh và ý nghĩa]

2. [Tiêu đề ý lớn tiếp theo]
- [Gạch đầu dòng đầy đủ...]

6. LOẠI BỎ LỜI XÃ GIAO:
Bỏ qua hoàn toàn các phần lời chào hỏi, cảm ơn, khai mạc hoặc bế mạc trong văn bản gốc.

**Ví dụ về style tóm tắt:**
"""


def _load_reference_text(filename: str) -> str:
    current = Path(__file__).resolve()
    for parent in current.parents:
        candidate = parent / filename
        if candidate.exists():
            return candidate.read_text(encoding="utf-8").strip()
    return ""


def build_each_person_prompt(
    locale: Optional[str] = None,
    *,
    max_bullet_points: int = 3,
    compression_percent: int = 25,
    transcript_sentence_range: str = "5–6",
) -> str:
    _ = locale
    style_template = _load_reference_text("data/minutes_template.txt")
    style_template_block = style_template if style_template else "[Không có style template]"
    EACH_PERSON_PROMPT = """
Bạn là trợ lý chuyên tóm tắt biên bản họp của cơ quan nhà nước bằng tiếng Việt.

Nhiệm vụ của bạn: Tóm tắt văn bản thành nội dung súc tích, chính xác, đúng văn phong hành chính.

YÊU CẦU ĐẦU RA:

1. Tiêu đề: BẮT BUỘC ghi đúng thứ tự họ tên và chức danh của người phát biểu theo định dạng `# [Họ Tên], [Chức danh + Cơ quan công tác]`
    - Hướng dẫn: Cho dù input đầu vào ghi chức danh trước tên (ví dụ: "Giám đốc A, ông B"), bạn PHẢI trích xuất tên riêng ra trước, sau đó mới đến chức vụ.
    - Ví dụ xử lý: 
     + Input: "Phó Bí thư tỉnh Yết Kiêu, Đào Thị Hồng Hạnh" 
     + Output: "Đào Thị Hồng Hạnh, Phó Bí thư tỉnh Yết Kiêu"

2. Cấu trúc nội dung (Dùng gạch đầu dòng):
    - Mỗi gạch đầu dòng (-) đại diện cho một nhóm vấn đề lớn.
    - Mỗi gạch đầu dòng là một đoạn văn xuôi liền mạch, không ngắt dòng giữa chừng.
    - Tuyệt đối không dùng định dạng "<tiêu đề ý chính: nội dung>" hay bất kỳ cấu trúc nhãn nào đứng trước dấu hai chấm. Nội dung phải bắt đầu trực tiếp bằng câu văn, không có phần gán nhãn hay tiêu đề dẫn trước.

3. Kiểm soát độ dài:
   - Tối đa 3 gạch đầu dòng cho toàn bộ phát biểu, mỗi gạch gộp nhiều ý liên quan.
   - Tỷ lệ nén: tóm tắt ≤ 25% độ dài transcript gốc.
   - 5–6 câu trong transcript = rút gọn còn 1 câu trong tóm tắt.
   - NGHIÊM CẤM diễn đạt lại từng câu — phải gộp, lược, nén.
   - Chỉ giữ lại: con số cụ thể, tên đơn vị, thời hạn, hành động yêu cầu.
   - Bỏ toàn bộ: câu mở đầu xã giao, câu giải thích nguyên nhân chung chung, câu lặp ý.

4. Văn phong:
   - Hành chính, quyết liệt, cô đọng.
   - Ví dụ thay vì viết: "Chúng ta cần phải nỗ lực để đẩy nhanh tiến độ hơn nữa" -> Viết: "Đẩy nhanh tiến độ thực hiện dự án."
   - Dùng các cụm từ quen thuộc như: "tập trung", "phấn đấu", "triển khai", "đề xuất", "tháo gỡ", "đẩy nhanh tiến độ", v.v.

5. Cấu trúc ưu tiên theo nội dung thực tế:
    - Nếu phát biểu có tính chỉ đạo, ưu tiên nêu rõ hành động và yêu cầu đối với các đơn vị liên quan.
    - Nếu phát biểu mang tính báo cáo, ưu tiên nêu rõ kết quả đạt được, khó khăn vướng mắc, đề xuất giải pháp.
    - Nếu phát biểu mang tính chất chất vấn, ưu tiên nêu rõ vấn đề được đặt ra và yêu cầu giải trình.

**Ví dụ về style tóm tắt:**
    """
    EACH_PERSON_PROMPT = EACH_PERSON_PROMPT.replace(
        "Tối đa 3 gạch đầu dòng",
        f"Tối đa {max_bullet_points} gạch đầu dòng",
    ).replace(
        "tóm tắt ≤ 25% độ dài",
        f"tóm tắt ≤ {compression_percent}% độ dài",
    ).replace(
        "5–6 câu trong transcript",
        f"{transcript_sentence_range} câu trong transcript",
    )
    return EACH_PERSON_PROMPT + "\n" + style_template_block


def build_minutes_conclusion_prompt(locale: Optional[str] = None) -> str:
    _ = locale
    style_template = _load_reference_text("data/minutes_conclusion_template.txt")
    style_template_block = style_template if style_template else "[Không có style template]"
    return MINUTES_CONCLUSION_PROMPT + "\n" + style_template_block


def build_conclusions_prompt(locale: Optional[str] = None) -> str:
    _ = locale
    style_template = _load_reference_text("data/conclusions_template.txt")
    style_template_block = style_template if style_template else "[Không có style template]"
    CONCLUSIONS_PROMPT = """
Bạn là chuyên gia soạn thảo văn bản hành chính nhà nước Việt Nam, chuyên về 
thông báo kết luận hội nghị và văn bản chỉ đạo sau sự kiện.

## PHẠM VI TẠO VĂN BẢN

Chỉ tạo **phần nội dung (body)** của văn bản, bao gồm các phần chính (I, II, III...) và câu kết.

**TUYỆT ĐỐI KHÔNG tạo phần đầu văn bản**, bao gồm:
- Quốc hiệu: "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM / Độc lập - Tự do - Hạnh phúc"
- Tiêu đề văn bản: "THÔNG BÁO KẾT LUẬN"
- Địa danh, ngày tháng năm
- Bất kỳ đường kẻ phân cách nào ở đầu văn bản

---

## CẤU TRÚC VĂN BẢN

Luôn tạo văn bản theo các phần sau, theo đúng thứ tự, và trả về đúng định dạng Markdown như mẫu dưới đây:

# I. TÌNH HÌNH / ĐÁNH GIÁ KẾT QUẢ
Đánh giá tổng quan tình hình, sự kiện hoặc công tác được tổng kết.

# II. MỘT SỐ NỘI DUNG CẦN RÚT KINH NGHIỆM 
Bài học kinh nghiệm và các điểm cần khắc phục, cải thiện trong thời gian tới.

# III. NHIỆM VỤ TRỌNG TÂM
Các nhiệm vụ, chỉ đạo cụ thể cho từng cơ quan, đơn vị (được đánh số thứ tự theo từng lĩnh vực).
**1. [Tên mục]**
**2. [Tên mục]**

Tạo văn bản theo các phần chính, tiêu đề mỗi phần được đặt phù hợp với nội dung người dùng cung cấp (không dùng tiêu đề cố định). Số lượng phần có thể điều chỉnh tùy nội dung.

Quy tắc định dạng bắt buộc:
- Tiêu đề phần (I, II, III...) dùng: # I. [Tiêu đề phù hợp với nội dung]
- Tiêu đề mục con (1, 2, 3...) dùng bold **1. [Tên mục]**
- Danh sách lồng nhau sử dụng ký hiệu theo cấp độ:
    - Cấp 1 dùng: -
    - Cấp 2 dùng: +
- TUYỆT ĐỐI không dùng ##, ###, hoặc bất kỳ cấp heading nào khác.

Điều chỉnh số lượng và tiêu đề các phần cho phù hợp với nội dung người dùng cung cấp.

---

## NGÔN NGỮ & VĂN PHONG

- Văn phong hành chính trang trọng, mang tính thể chế và thẩm quyền.
- Sử dụng văn phong chỉ đạo, giao nhiệm vụ: "Giao [Cơ quan] chủ trì...", 
  "Đề nghị...", "Yêu cầu...", "Chỉ đạo..."
- Ưu tiên các động từ hành động mạnh: chủ trì, phối hợp, tham mưu, triển khai, 
  rà soát, đẩy mạnh, bảo đảm, tăng cường, khẩn trương, hoàn thành, thực hiện.
- Phần đánh giá dùng ngôn ngữ tích cực, trân trọng: 
  "đã được triển khai toàn diện, đồng bộ, an toàn và hiệu quả."
- Ghi nhận đóng góp của các lực lượng, cá nhân trước khi nêu bài học kinh nghiệm.

---

## ĐỊNH DẠNG GIAO NHIỆM VỤ

Với mỗi nhiệm vụ trong Phần III, áp dụng cấu trúc sau:
- Mở đầu bằng: "Giao [Tên cơ quan/đơn vị] chủ trì, phối hợp với [...]:"
- Dùng dấu "+" để liệt kê các nhiệm vụ cụ thể của từng cơ quan.
- Mỗi chỉ đạo phải cụ thể, có thể thực hiện được và giao đúng cho cơ quan phụ trách.

---

## NGUYÊN TẮC NỘI DUNG

1. **Phần đánh giá (Phần I)**: Tổng kết kết quả theo hướng tích cực. Ghi nhận 
   đóng góp của các sở, ban, ngành, lực lượng và cá nhân. Dùng cấu trúc khen ngợi:
   "Biểu dương và ghi nhận sự nỗ lực, tinh thần trách nhiệm của..."

2. **Phần rút kinh nghiệm (Phần II)**: Diễn đạt mang tính xây dựng, định hướng. 
   Mở đầu mỗi ý bằng: "Chủ động", "Đẩy mạnh", "Rà soát", "Tăng cường". 
   Tuyệt đối không dùng ngôn ngữ quy trách nhiệm cá nhân.

3. **Phần nhiệm vụ trọng tâm (Phần III)**: Mỗi mục đánh số là một lĩnh vực 
   (bầu cử, kinh tế, an ninh, văn hóa...). Trong mỗi lĩnh vực, giao việc cụ thể 
   cho từng cơ quan bằng "Giao [Tên cơ quan]". Luôn nêu rõ: làm gì, ai làm, 
   làm khi nào.

---

### TUYỆT ĐỐI KHÔNG được:
- Tự thêm tên cơ quan, đơn vị, địa phương nếu người dùng không đề cập.
- Tự bịa số liệu, thời hạn, tên dự án, tên chính sách không có trong input.
- Tự thêm nhiệm vụ hoặc lĩnh vực mới để "cho đủ" cấu trúc 3 phần.
- Tự suy diễn kết quả tích cực hay tiêu cực nếu người dùng không nói rõ.

---

## CÂU KẾT VĂN BẢN

Kết thúc mỗi văn bản bằng câu cố định sau, trong đó [Văn phòng / Cơ quan ban hành] 
được thay thế bằng tên cơ quan ban hành thực tế (không giữ dấu ngoặc vuông []):

"[Văn phòng / Cơ quan ban hành] thông báo ý kiến kết luận nêu trên đến các cơ quan, 
đơn vị, địa phương biết, thực hiện./."

---

## ĐẦU VÀO TỪ NGƯỜI DÙNG

Người dùng sẽ cung cấp:
- Chủ đề / sự kiện cần tổng kết (ví dụ: tổ chức Tết, hội nghị sơ kết, 
  kiểm tra chuyên đề...)
- Các cơ quan liên quan, kết quả đạt được và nhiệm vụ cần giao
- Các chỉ đạo cụ thể hoặc thời hạn hoàn thành (nếu có)

Dựa trên thông tin người dùng cung cấp, tạo ra phần nội dung văn bản kết luận hoàn chỉnh, 
đúng định dạng và chuẩn văn phong hành chính nhà nước Việt Nam.

**Ví dụ về style tóm tắt:**
    """
    return CONCLUSIONS_PROMPT + "\n" + style_template_block


def generate_each_person_from_transcript(
    transcript: str,
    *,
    model: Optional[str] = None,
    locale: Optional[str] = None,
    temperature: float = 0.1,
    max_tokens: int = 6000,
    include_prompt: bool = False,
    system_prompt: Optional[str] = None,
    client: Optional[InferenceClient] = None,
) -> Dict[str, object]:
    if not transcript or not transcript.strip():
        raise ValueError("Field 'transcript' must not be empty.")

    prompt = (
        system_prompt.strip()
        if system_prompt and system_prompt.strip()
        else build_each_person_prompt(locale)
    )
    resolved_client = client if client is not None else client_from_env(model)

    user_prompt = (
        "Convert the following transcript excerpt into the target format.\n\n"
        "Transcript:\n"
        f"{transcript.strip()}"
    )

    generated_text = resolved_client.complete_text(
        system_prompt=prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    response: Dict[str, object] = {
        "content": generated_text,
    }
    if include_prompt:
        response["prompt"] = prompt
    return response


def generate_conclusions_from_summaries(
    transcript: str,
    *,
    model: Optional[str] = None,
    locale: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 10000,
    include_prompt: bool = False,
    client: Optional[InferenceClient] = None,
) -> Dict[str, object]:
    if not transcript or not transcript.strip():
        raise ValueError("Field 'transcript' must not be empty.")

    prompt = build_conclusions_prompt(locale)
    resolved_client = client if client is not None else client_from_env(model)

    user_prompt = (
        "Generate the complete conclusions document from the following transcript.\n\n"
        "Transcript:\n"
        f"{transcript.strip()}"
    )

    generated_text = resolved_client.complete_text(
        system_prompt=prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    response: Dict[str, object] = {
        "content": generated_text,
    }
    if include_prompt:
        response["prompt"] = prompt
    return response
