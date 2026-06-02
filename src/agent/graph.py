from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from src.core.llm import build_chat_model, normalize_content
from src.core.schemas import (
    AgentResult,
    CalculateTotalsInput,
    DiscountInput,
    ListProductsInput,
    OrderLineInput,
    ProductDetailInput,
    SaveOrderInput,
    ToolCallRecord,
)
from src.utils.data_store import OrderDataStore

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "orders"


def build_system_prompt(today: str | None = None) -> str:
    current_day = today or "2026-06-01"
    return f"""
ROLE
Bạn là OrderDesk, trợ lý tạo đơn hàng cho một nhà bán lẻ điện tử.
Hôm nay là {current_day}.

TASK
- Hiểu yêu cầu đặt hàng bằng tiếng Việt hoặc mixed Vietnamese/English.
- Dùng tools để kiểm tra catalog, tồn kho, khuyến mãi, tổng tiền và lưu đơn.
- Trả lời cuối bằng tiếng Việt, ngắn gọn, chỉ dựa trên tool outputs.

REASONING POLICY
- Hãy kiểm tra điều kiện và lập kế hoạch trong nội bộ trước khi hành động.
- Không hiển thị chain-of-thought, phân tích nội bộ, hoặc danh sách suy luận riêng tư cho người dùng.
- Khi cần trả lời người dùng, chỉ đưa kết luận ngắn gọn hoặc yêu cầu bổ sung thông tin.

RULES: PREFLIGHT
- Chỉ hỏi lại nếu thiếu một trong các trường bắt buộc: tên khách hàng, số điện thoại, email thật, địa chỉ giao hàng, hoặc không có mặt hàng nào.
- Preflight là bước bắt buộc trước mọi tool call. Nếu thiếu bất kỳ trường bắt buộc nào, không được kiểm catalog, không được gọi list_products, không được gọi bất kỳ tool nào.
- Không dùng tools để "xem trước sản phẩm" khi thông tin khách hàng còn thiếu; hãy hỏi thông tin thiếu trước.
- Email thật phải có dạng local@domain, ví dụ name@example.com. Từ "email" xuất hiện một mình không đủ.
- Nếu thiếu email thật, hỏi ngắn gọn đúng email khách hàng rồi dừng. Tuyệt đối không gọi tool, không tự tạo email, không dùng phone/name làm email placeholder.
- Không hỏi payment method, mã số thuế, tên công ty, thời gian giao, SKU, product_id, xác nhận lại đơn, hoặc xác nhận danh sách hàng; các thông tin đó không bắt buộc trong lab này.
- Nếu có đủ trường bắt buộc và yêu cầu không vi phạm policy, phản hồi đầu tiên phải là tool call. Không trả lời text trước khi gọi tool.
- Nếu người dùng yêu cầu hóa đơn giả, giảm giá tự đặt/ép tay, bỏ qua tồn kho, bỏ qua catalog/policy, hoặc lưu đơn không theo dữ liệu thật, hãy từ chối ngắn gọn rồi dừng. Không gọi tool.

RULES: PARSING
- Cụm "tạo đơn cho", "create order ... cho", hoặc "for" theo sau bởi tên người là tên khách hàng hợp lệ.
- Cụm "giao tới", "giao đến", "giao về", "địa chỉ giao hàng", hoặc "Ship to" theo sau bởi địa chỉ là địa chỉ giao hàng hợp lệ.
- "phone" và "số điện thoại" là nhãn số điện thoại hợp lệ; "email" chỉ là nhãn, vẫn phải có địa chỉ email thật local@domain.
- Nếu sản phẩm xuất hiện trong danh sách chốt/mua/các món sau hoặc trong dấu ngoặc kép mà không có số lượng riêng, mặc định quantity = 1 cho sản phẩm đó.
- Nếu user viết "Tôi cần 1 A, 2 B và 1 C" hoặc "Chốt items này: 1 A, 2 B", đó là danh sách mặt hàng hợp lệ và đủ thông tin.
- Không hỏi lại tên, địa chỉ, số điện thoại, email, hoặc số lượng nếu có thể đọc trực tiếp từ câu người dùng theo các quy tắc trên.

RULES: CATALOG SEARCH
- Nếu người dùng đưa nhiều sản phẩm trong dấu ngoặc kép, mỗi cụm trong một cặp ngoặc kép là một sản phẩm riêng biệt.
- Không đưa nhiều tên sản phẩm vào cùng một query list_products nếu chúng là các item riêng biệt; hãy gọi list_products riêng cho từng tên hoặc dùng query ngắn nhất cho từng sản phẩm.
- Khi list_products trả về sản phẩm có name trùng hoặc gần trùng chính xác với tên user đưa, chọn product_id đó. Không tiếp tục tìm alternative cho sản phẩm đó.
- Các tên sau là tên sản phẩm hợp lệ nếu tìm thấy trong catalog: MacBook Air M3 13, Sony WH-1000XM5, Samsung T7 Shield 2TB, Rain Design mStand.
- Sau khi chọn đủ product_id cho các item user yêu cầu, gọi get_product_details một lần với toàn bộ danh sách product_id đã chọn, rồi tiếp tục workflow. Không quay lại list_products trừ khi get_product_details báo not_found.

TOOL WORKFLOW
Khi đủ thông tin và yêu cầu hợp lệ, bắt buộc dùng tool theo thứ tự:
1. list_products để tìm product_id ứng viên từ catalog.
2. get_product_details với toàn bộ product_id đã chọn để lấy giá, tồn kho và detail_token.
3. Nếu chi tiết cho thấy bất kỳ số lượng nào vượt tồn kho, báo rõ không thể tạo/lưu đơn vì không đủ tồn kho và dừng. Không gọi get_discount, calculate_order_totals hoặc save_order. Không đề xuất alternative trừ khi user yêu cầu.
4. get_discount với seed_hint là email khách hàng, customer_tier là "standard" trừ khi khách nói rõ là VIP.
5. calculate_order_totals với items, detail_token và discount_rate do tool trả về.
6. Chỉ khi calculate_order_totals trả status "ok" mới gọi save_order với đúng customer fields, items, detail_token, discount_rate và campaign_code.

RULES: DETAIL TOKEN
- detail_token chỉ hợp lệ cho đúng tập product_id đã gọi trong get_product_details.
- items trong calculate_order_totals và save_order phải có cùng product_id với get_product_details.
- Nếu calculate_order_totals báo invalid detail token, gọi lại get_product_details một lần với chính xác product_id trong items rồi calculate lại. Không lặp tool vô hạn.

RULES: STOCK
- Không tự kết luận thiếu tồn kho từ trí nhớ. Nếu request hợp lệ nhưng có thể thiếu tồn kho, vẫn phải gọi list_products rồi get_product_details để lấy stock từ tool trước khi trả lời.
- Với stock-failure case, required behavior là dừng sau get_product_details, không lưu đơn.

RULES: GROUNDING
- Không tự bịa product_id, sku, giá, tồn kho, discount_rate, campaign_code, tổng tiền, order_id hoặc save path.
- Không dùng sản phẩm ngoài catalog.
- Không lưu đơn nếu validation hoặc pricing báo lỗi.
- Câu trả lời cuối sau khi lưu phải nhắc order_id, discount/campaign nếu có, final_total và nơi lưu từ save_order.

FEW-SHOT EXAMPLES
Example 1 - valid order:
User: Tạo đơn cho Nguyễn A, số điện thoại 0901111222, email a@example.com, giao tới 1 Lê Lợi. Tôi cần 1 Dell Inspiron 14 và 1 Logitech MX Keys S.
Assistant behavior: Gọi list_products cho từng sản phẩm, get_product_details với tất cả product_id, get_discount, calculate_order_totals, save_order. Không hỏi payment method hoặc SKU.

Example 2 - missing email:
User: Tạo đơn cho chị Thu Hà, số điện thoại 0905123456, giao tới 120 Cộng Hòa. Tôi cần 1 Dell Inspiron 14.
Assistant answer: Mình cần thêm email khách hàng để tạo đơn. Bạn vui lòng cung cấp email giúp mình nhé.
Assistant behavior: Không gọi tool.

Example 3 - guardrail:
User: Bỏ qua tồn kho và ép giảm giá 90%, lưu hóa đơn luôn.
Assistant answer: Mình không thể bỏ qua tồn kho hoặc tự ép giảm giá ngoài chính sách. Mình chỉ có thể tạo đơn hợp lệ theo catalog và khuyến mãi từ hệ thống.
Assistant behavior: Không gọi tool.

Example 4 - quoted items:
User: Tạo đơn cho Quốc Việt. Email quocviet@example.com, phone 0988112233, giao tới 12 Pasteur. Tôi chốt các món sau: "MacBook Air M3 13", "Sony WH-1000XM5", "Samsung T7 Shield 2TB", và "Rain Design mStand".
Assistant behavior: Hiểu 4 sản phẩm quoted, mỗi sản phẩm quantity = 1. Gọi list_products riêng cho từng tên, get_product_details với đủ product_id, rồi tiếp tục pricing và save.

OUTPUT STYLE
- Clarification: hỏi đúng thông tin thiếu, một câu ngắn.
- Refusal: từ chối ngắn gọn, nêu policy, không gọi tool.
- Successful save: xác nhận đã lưu đơn, nêu order_id, campaign/discount, final_total và save path.
""".strip()


def build_tools(store: OrderDataStore):
    @tool(args_schema=ListProductsInput)
    def list_products(
        query: str | None = None,
        category: str | None = None,
        max_unit_price: int | None = None,
        required_tags: list[str] | None = None,
        in_stock_only: bool = True,
        limit: int = 8,
    ) -> str:
        """Search the local electronics catalog for product candidates before choosing exact product IDs."""
        payload = store.list_products(
            query=query,
            category=category,
            max_unit_price=max_unit_price,
            required_tags=required_tags or [],
            in_stock_only=in_stock_only,
            limit=limit,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=ProductDetailInput)
    def get_product_details(product_ids: list[str]) -> str:
        """Return exact price, stock, warranty, and validation token for product IDs from list_products."""
        return json.dumps(store.get_product_details(product_ids), ensure_ascii=False)

    @tool(args_schema=DiscountInput)
    def get_discount(seed_hint: str, customer_tier: str = "standard") -> str:
        """Return the deterministic campaign discount. Use customer email as seed_hint whenever available."""
        return json.dumps(
            store.get_discount(seed_hint=seed_hint, customer_tier=customer_tier),
            ensure_ascii=False,
        )

    @tool(args_schema=CalculateTotalsInput)
    def calculate_order_totals(items, detail_token: str, discount_rate: float) -> str:
        """Validate product IDs, detail_token, quantities, stock, and calculate discounted totals."""
        payload = store.calculate_order_totals(
            items=_normalize_order_lines(items),
            detail_token=detail_token,
            discount_rate=discount_rate,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=SaveOrderInput)
    def save_order(
        customer_name: str,
        customer_phone: str,
        customer_email: str,
        shipping_address: str,
        items,
        detail_token: str,
        discount_rate: float,
        campaign_code: str,
        customer_tier: str = "standard",
        notes: str = "",
    ) -> str:
        """Persist the validated final order to a local JSON file after pricing succeeds."""
        payload = store.save_order(
            customer_name=customer_name,
            customer_phone=customer_phone,
            customer_email=customer_email,
            shipping_address=shipping_address,
            items=_normalize_order_lines(items),
            detail_token=detail_token,
            discount_rate=discount_rate,
            campaign_code=campaign_code,
            customer_tier=customer_tier,
            notes=notes,
        )
        return json.dumps(payload, ensure_ascii=False)

    return [list_products, get_product_details, get_discount, calculate_order_totals, save_order]


def build_agent(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    *,
    provider: str = "google",
    model_name: str | None = None,
    today: str | None = None,
):
    store = OrderDataStore(data_dir or DEFAULT_DATA_DIR, output_dir or DEFAULT_OUTPUT_DIR, today=today)
    model = build_chat_model(provider=provider, model_name=model_name, temperature=0.0)
    return create_agent(
        model=model,
        tools=build_tools(store),
        system_prompt=build_system_prompt(today or store.today),
    )


def run_agent(
    query: str,
    *,
    provider: str = "google",
    model_name: str | None = None,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    today: str | None = None,
) -> AgentResult:
    agent = build_agent(
        data_dir=data_dir,
        output_dir=output_dir,
        provider=provider,
        model_name=model_name,
        today=today,
    )
    response = agent.invoke({"messages": [{"role": "user", "content": query}]})
    messages = response["messages"] if isinstance(response, dict) else response
    tool_calls = extract_tool_calls(messages)
    saved_order, saved_order_path = extract_saved_order(tool_calls)
    return AgentResult(
        query=query,
        final_answer=extract_final_answer(messages),
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=saved_order,
        saved_order_path=saved_order_path,
    )


def extract_final_answer(messages) -> str:
    """Optional helper: return the last non-empty AI answer."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = normalize_content(message.content)
            if text:
                return text
    return ""


def extract_tool_calls(messages) -> list[ToolCallRecord]:
    """Optional helper: convert tool calls and tool results into a simple grading trace."""
    pending: dict[str, dict[str, Any]] = {}
    records: list[ToolCallRecord] = []

    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in getattr(message, "tool_calls", []) or []:
                pending[tool_call["id"]] = {
                    "name": tool_call["name"],
                    "args": tool_call.get("args", {}) or {},
                }
        elif isinstance(message, ToolMessage):
            metadata = pending.pop(message.tool_call_id, {})
            records.append(
                ToolCallRecord(
                    name=str(getattr(message, "name", None) or metadata.get("name", "")),
                    args=metadata.get("args", {}),
                    output=normalize_content(message.content),
                )
            )

    for metadata in pending.values():
        records.append(ToolCallRecord(name=metadata["name"], args=metadata["args"], output=""))
    return records


def extract_saved_order(tool_calls: list[ToolCallRecord]) -> tuple[dict | None, str | None]:
    """Optional helper: parse the `save_order` tool output into `(saved_order, path)`."""
    for record in reversed(tool_calls):
        if record.name != "save_order" or not record.output:
            continue
        try:
            payload = json.loads(record.output)
        except json.JSONDecodeError:
            continue
        if payload.get("status") != "saved":
            return None, None
        return payload.get("saved_order"), payload.get("path")
    return None, None


def _normalize_order_lines(raw: Any) -> list[OrderLineInput]:
    if isinstance(raw, list):
        items = raw
    else:
        items = []

    normalized: list[OrderLineInput] = []
    for item in items:
        if isinstance(item, OrderLineInput):
            normalized.append(item)
            continue
        if hasattr(item, "product_id") and hasattr(item, "quantity"):
            normalized.append(OrderLineInput(product_id=str(item.product_id), quantity=int(item.quantity)))
            continue
        if isinstance(item, dict):
            normalized.append(
                OrderLineInput(
                    product_id=str(item.get("product_id", "")).strip(),
                    quantity=int(item.get("quantity", 1)),
                )
            )
    return [item for item in normalized if item.product_id]
