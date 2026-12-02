### 1. Giải thích các chỉ số (Metrics)
Báo cáo dưới đây đánh giá sức khỏe tài chính dựa trên Thu nhập gross **30.000.000đ/tháng** (quy đổi ròng ~**26.086.957đ/tháng**), quỹ dự phòng ban đầu **20.000.000đ** và lạm phát dự kiến **3,8%/năm**:
* **Expense Health Ratios (Tỷ lệ chi tiêu chuẩn trên thu nhập):** Nhà ở (Housing) chuẩn **25–39%** gross; Đi lại (Transportation) **10–15%** gross; Y tế (Healthcare) **2–5%** gross; Thực phẩm (Food) **8–15%** gross (hoặc **~12%** tổng chi tiêu); Nuôi con (Childcare) **7–10%** gross.
* **DTI (Debt-to-Income trên thu nhập ròng):** Tổng nghĩa vụ trả nợ hàng tháng / thu nhập ròng. Ngưỡng chuẩn: **<30%** An toàn, **30%–40%** Cần lưu ý, **>40%** Rủi ro cao.
* **Net Cashflow & Savings Rate:** Dòng tiền ròng hàng tháng và tỷ lệ tiết kiệm (`Dòng tiền ròng / Thu nhập ròng`), mục tiêu **15–20%** trở lên.
* **Emergency Fund Coverage (Runway):** Số tháng quỹ dự phòng cuối kỳ đủ trang trải chi phí thiết yếu + trả nợ của tháng đó, mục tiêu **3–6 tháng**.
* **Quy tắc 50/30/20:** Needs (thiết yếu) **≤ 50%**, Wants (mong muốn & chi đột xuất) **≤ 30%**, Savings & Debt (tích lũy & trả nợ) **≥ 20%**.
### 2. Tổng quan tình trạng tài chính
* **Xếp hạng rủi ro tổng thể:** **Cần lưu ý (CAN_LUU_Y)**.
* **Điểm nổi bật:** Đỉnh DTI đạt **28,7%** (tại T+1 đến T+3, trạng thái `SAFE`); Runway khởi điểm **1,38 tháng**, thấp nhất **1,49 tháng** tại **T+1** (quỹ thấp nhất **21.565.168đ**, trạng thái `WATCH`); Tỷ lệ tiết kiệm trung bình **51,1%** (`SAFE`). Không có tháng nào âm dòng tiền.
* **Phân bổ 50/30/20:** Giai đoạn cơ sở đạt Needs **26,8%** / Wants **0,0%** / Savings & Debt **73,2%**; tháng căng nhất (**T+1**) là **26,9%** / **38,3%** / **34,8%**.
* **Cảnh báo kích hoạt (`triggered_flags`):**
  * `RESERVE_BELOW_3_MONTHS_RUNWAY` (WATCH): giá trị thực tế **1.49** so với ngưỡng **3.0** tại T+1, T+2.
  * `ALLOC_WANTS_SPIKE_OVER_30_PCT` (WATCH): giá trị thực tế **0.383** so với ngưỡng **0.3** tại T+1.
* **Cảnh báo hạng mục (`category_flags`):** `FOOD_OVER_12_PCT_EXPENSE`, `PLANNED_SAVINGS_BELOW_15_PCT_GROSS`
* **Lưu ý độ tin cậy:** Độ tin cậy dữ liệu: **medium** (`is_expense_estimated = false`). Dữ liệu chi tiêu đã được khai báo đầy đủ.
### 3. Mô phỏng hồ sơ tài chính (12 tháng)
| Tháng | Thu nhập ròng | Chi cố định (có lạm phát) | Chi biến đổi | Nợ hiện tại | Trả góp mới | Chi đột xuất | Dòng tiền ròng | Tỷ lệ tiết kiệm | Dự phòng đầu kỳ | Dự phòng cuối kỳ | DTI | Runway (tháng) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T+1 | 26.086.957 | 3.009.338 | 4.012.451 | 2.500.000 | 5.000.000 | 10.000.000 | 1.565.168 | 6,0% | 20.000.000 | 21.565.168 | 28,7% | 1,49 |
| T+2 | 26.086.957 | 3.018.706 | 4.024.941 | 2.500.000 | 5.000.000 | 0 | 11.543.310 | 44,2% | 21.565.168 | 33.108.478 | 28,7% | 2,28 |
| T+3 | 26.086.957 | 3.028.103 | 4.037.470 | 2.500.000 | 5.000.000 | 0 | 11.521.384 | 44,2% | 33.108.478 | 44.629.862 | 28,7% | 3,06 |
| T+4 | 26.086.957 | 3.037.529 | 4.050.038 | 0 | 5.000.000 | 0 | 13.999.390 | 53,7% | 44.629.862 | 58.629.252 | 19,2% | 4,85 |
| T+5 | 26.086.957 | 3.046.984 | 4.062.645 | 0 | 5.000.000 | 0 | 13.977.328 | 53,6% | 58.629.252 | 72.606.580 | 19,2% | 6,00 |
| T+6 | 26.086.957 | 3.056.469 | 4.075.291 | 0 | 5.000.000 | 0 | 13.955.197 | 53,5% | 72.606.580 | 86.561.777 | 19,2% | 7,14 |
| T+7 | 26.086.957 | 3.065.983 | 4.087.977 | 0 | 5.000.000 | 0 | 13.932.997 | 53,4% | 86.561.777 | 100.494.774 | 19,2% | 8,27 |
| T+8 | 26.086.957 | 3.075.527 | 4.100.702 | 0 | 5.000.000 | 0 | 13.910.728 | 53,3% | 100.494.774 | 114.405.502 | 19,2% | 9,40 |
| T+9 | 26.086.957 | 3.085.100 | 4.113.467 | 0 | 5.000.000 | 0 | 13.888.390 | 53,2% | 114.405.502 | 128.293.892 | 19,2% | 10,52 |
| T+10 | 26.086.957 | 3.094.704 | 4.126.271 | 0 | 5.000.000 | 0 | 13.865.982 | 53,2% | 128.293.892 | 142.159.874 | 19,2% | 11,63 |
| T+11 | 26.086.957 | 3.104.337 | 4.139.116 | 0 | 0 | 0 | 18.843.504 | 72,2% | 142.159.874 | 161.003.378 | 0,0% | 22,23 |
| T+12 | 26.086.957 | 3.114.000 | 4.152.000 | 0 | 0 | 0 | 18.820.957 | 72,1% | 161.003.378 | 179.824.335 | 0,0% | 24,75 |
**Diễn biến dòng tiền theo giai đoạn:**
* **Giai đoạn đầu (`T+1` đến `T+3`):** Áp lực nợ ở mức đỉnh **28,7%** (T+1 đến T+3), quỹ dự phòng chạm đáy **21.565.168đ** tại **T+1** (Runway **1,49 tháng**).
* **Giai đoạn giữa & cuối (`T+4` đến `T+12`):** Khi các khoản trả góp dần tất toán, dòng tiền ròng cải thiện lên **18.820.957đ/tháng** tại `T+12`, đưa quỹ dự phòng cuối năm đạt **179.824.335đ** (Runway **24,75 tháng**).
### 4. Phân tích các kịch bản thay thế
| Kịch bản | Mức rủi ro | Đỉnh DTI | Dòng tiền ròng thấp nhất | Quỹ thấp nhất | Runway thấp nhất |
| --- | --- | ---: | ---: | ---: | ---: |
| Kịch bản gốc | Cần lưu ý (CAN_LUU_Y) | 28,7% | 1.565.168 | 21.565.168 (T+1) | 1,49 tháng |
| Trả góp 12 tháng (4.166.667đ/tháng) | Cần lưu ý (CAN_LUU_Y) | 25,6% | 2.398.501 | 22.398.501 (T+1) | 1,64 tháng |
Nhìn chung, các kịch bản thay thế giúp cải thiện đáng kể dòng tiền ròng thấp nhất và giảm áp lực đỉnh DTI so với phương án gốc.
### 5. Hướng dẫn hành động
Tình hình tài chính **cần lưu ý kiểm soát** ở một số tháng cao điểm.
* **Kiểm soát ngân sách thực phẩm (Food vượt ngưỡng):** Lập danh sách mua sắm cố định trước khi đi chợ/siêu thị và tận dụng săn sale/coupon điện tử.
* **Hãm chi tiêu Wants tại T+1 (38,3% > 30%):** Hạn chế ăn ngoài/đặt đồ (xem menu & giá trước khi gọi món), kiểm kê và hủy bỏ các gói giải trí/đăng ký không còn dùng.
* **Củng cố quỹ dự phòng (Runway thấp nhất 1,49 tháng < 3 tháng):** Tạm hoãn hoặc chia nhỏ các khoản chi đột xuất chưa cấp bách để ưu tiên bồi đắp quỹ khẩn cấp lên tối thiểu 3 tháng chi phí thiết yếu.