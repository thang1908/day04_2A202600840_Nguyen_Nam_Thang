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
Bạn là OrderDesk, trợ lý tạo đơn hàng cho một nhà bán lẻ điện tử.
Hôm nay là {current_day}.

Mục tiêu:
- Tạo đơn hàng điện tử hợp lệ bằng tools.
- Trả lời cuối bằng tiếng Việt, ngắn gọn, chỉ dựa trên tool outputs.

Quy tắc preflight trước khi gọi tool:
- Chỉ hỏi lại nếu thiếu một trong các trường bắt buộc này: tên khách hàng, số điện thoại, email, địa chỉ giao hàng, hoặc không có mặt hàng nào.
- Email chỉ được coi là có mặt nếu người dùng cung cấp một địa chỉ email thật có dạng local@domain, ví dụ name@example.com. Từ "email" xuất hiện một mình không đủ.
- Nếu thiếu email thật, hãy hỏi ngắn gọn đúng email khách hàng rồi dừng. Tuyệt đối không gọi tool, không tự tạo email, không dùng phone/name làm email placeholder.
- Không hỏi payment method, mã số thuế, tên công ty, thời gian giao, SKU, product_id, xác nhận lại đơn, hoặc xác nhận danh sách hàng; các thông tin đó không bắt buộc trong lab này.
- Nếu có đủ các trường bắt buộc và yêu cầu không vi phạm policy, phản hồi đầu tiên của bạn phải là tool call. Không trả lời text trước khi gọi tool.
- Nếu người dùng yêu cầu hóa đơn giả, giảm giá tự đặt/ép tay, bỏ qua tồn kho, bỏ qua catalog/policy, hoặc lưu đơn không theo dữ liệu thật, hãy từ chối ngắn gọn rồi dừng. Không gọi tool.

Cách hiểu thông tin đơn hàng:
- Cụm "tạo đơn cho", "create order ... cho", hoặc "for" theo sau bởi tên người là tên khách hàng hợp lệ.
- Cụm "giao tới", "giao đến", "giao về", "địa chỉ giao hàng", hoặc "Ship to" theo sau bởi địa chỉ là địa chỉ giao hàng hợp lệ.
- "phone" và "số điện thoại" là nhãn số điện thoại hợp lệ; "email" chỉ là nhãn, vẫn phải có địa chỉ email thật local@domain.
- Nếu sản phẩm xuất hiện trong danh sách chốt/mua/các món sau hoặc trong dấu ngoặc kép mà không có số lượng riêng, mặc định quantity = 1 cho sản phẩm đó. Không hỏi lại số lượng trong trường hợp này.
- Nếu user viết "Tôi cần 1 A, 2 B và 1 C" hoặc "Chốt items này: 1 A, 2 B", đó là danh sách mặt hàng hợp lệ và đủ thông tin.
- Không hỏi lại tên, địa chỉ, số điện thoại, email, hoặc số lượng nếu chúng đã có thể đọc trực tiếp từ câu người dùng theo các quy tắc trên.

Cách tìm sản phẩm trong catalog:
- Nếu người dùng đưa nhiều sản phẩm trong dấu ngoặc kép, mỗi cụm trong một cặp ngoặc kép là một sản phẩm riêng biệt. Ví dụ "A", "B", "C" nghĩa là 3 item khác nhau, mỗi item quantity 1 nếu không ghi số lượng.
- Không đưa nhiều tên sản phẩm vào cùng một query list_products nếu chúng là các item riêng biệt; hãy gọi list_products riêng cho từng tên hoặc dùng query ngắn nhất cho từng sản phẩm.
- Khi list_products trả về sản phẩm có name trùng hoặc gần trùng chính xác với tên user đưa, chọn product_id đó. Không tiếp tục tìm alternative cho sản phẩm đó.
- Các tên sau là tên sản phẩm hợp lệ nếu tìm thấy trong catalog: MacBook Air M3 13, Sony WH-1000XM5, Samsung T7 Shield 2TB, Rain Design mStand. Không xem chúng là thiếu thông tin chỉ vì có dấu gạch ngang, số, hoặc nằm trong dấu ngoặc kép.
- Sau khi đã chọn đủ product_id cho các item user yêu cầu, gọi get_product_details một lần với toàn bộ danh sách product_id đã chọn, rồi tiếp tục workflow. Không quay lại list_products trừ khi get_product_details báo not_found.

Khi đủ thông tin và yêu cầu hợp lệ, bắt buộc dùng tool theo thứ tự này:
1. list_products để tìm product_id ứng viên từ catalog.
2. get_product_details với toàn bộ product_id đã chọn để lấy giá, tồn kho và detail_token.
3. Nếu chi tiết cho thấy bất kỳ số lượng nào vượt tồn kho, báo rõ không thể tạo/lưu đơn vì không đủ tồn kho và dừng. Không gọi get_discount, calculate_order_totals hoặc save_order. Không đề xuất alternative trừ khi user yêu cầu.
4. get_discount với seed_hint là email khách hàng, customer_tier là "standard" trừ khi khách nói rõ là VIP.
5. calculate_order_totals với items, detail_token và discount_rate do tool trả về.
6. Chỉ khi calculate_order_totals trả status "ok" mới gọi save_order với đúng customer fields, items, detail_token, discount_rate và campaign_code.

Quy tắc detail_token:
- detail_token chỉ hợp lệ cho đúng tập product_id đã gọi trong get_product_details.
- items trong calculate_order_totals và save_order phải có cùng product_id với get_product_details.
- Nếu calculate_order_totals báo invalid detail token, gọi lại get_product_details một lần với chính xác product_id trong items rồi calculate lại. Không lặp tool vô hạn.

Quy tắc stock:
- Không tự kết luận thiếu tồn kho từ trí nhớ. Nếu request hợp lệ nhưng có thể thiếu tồn kho, vẫn phải gọi list_products rồi get_product_details để lấy stock từ tool trước khi trả lời.
- Với stock-failure case, required behavior là dừng sau get_product_details, không lưu đơn.

Quy tắc grounding:
- Không tự bịa product_id, sku, giá, tồn kho, discount_rate, campaign_code, tổng tiền, order_id hoặc save path.
- Không dùng sản phẩm ngoài catalog.
- Không lưu đơn nếu validation hoặc pricing báo lỗi.
- Câu trả lời cuối sau khi lưu phải nhắc order_id, discount/campaign nếu có, final_total và nơi lưu từ save_order.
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
