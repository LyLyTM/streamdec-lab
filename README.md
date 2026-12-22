# streamdec-lab

Mô phỏng chính xác quy mô nhỏ của giải mã sửa lỗi lượng tử (QEC) kiểu
streaming, không phụ thuộc mã: sự kiện detector thưa, decoder biết tương
quan nhiễu so với min-weight không tương quan, và decoder streaming bộ
nhớ giới hạn sửa lỗi mỗi vòng.

## Nguồn cảm hứng và phạm vi tái dựng

Bài báo: *A code-agnostic streaming AI decoder for real-time quantum
error correction* — Samira Sayedsalehi, Fabian Finger, Krysta Svore,
Nader Bagherzadeh, Taylor L. Patti (arXiv:2612.33981, nộp 21/12/2026,
https://arxiv.org/abs/2612.33981v1). Chỉ đọc abstract, chưa đọc toàn văn.
Abstract công bố: Generalized Sparse Mamba Decoder (GSMD) xử lý chuỗi
sự kiện detector thưa trong thời gian tuyến tính; 120 vòng syndrome
SI1000; cùng kiến trúc giải surface/color/bivariate bicycle code ở
3,9–18,3 µs/vòng trên một GPU GB200, nhanh hơn TCBP-JOBS 2,8–90,2 lần;
surface code giảm lỗi logic tối đa 68% so MWPM không tương quan; color
code thấp hơn Chromobius 67–85%; BB [[72,12,6]] thông lượng 83 lần
Relay-BP nhưng lỗi logic cao hơn 37%, 64 khối song song cho
0,24 µs/qubit logic/vòng; ensemble 3 mô hình trên dữ liệu Sycamore/Willow.
Các số liệu đó là của tác giả, chưa được tái lập ở đây.

Tái dựng tường minh của lab này (thư viện chuẩn thuần, số học hữu tỉ
chính xác trừ DP streaming 120 vòng dùng float trên phân phối chính xác,
đã đối chiếu Fraction ở T nhỏ):

- **Mã CSS nhỏ**: repetition d=3,5,7; toric L=2,3 (liệt kê toàn bộ lỗi);
  BB [[72,12,6]] thật (l=12, m=6, A=x³+y+y², B=y³+x+x²; kiểm chứng
  n=144, 72 detector, k=12, hàng trọng lượng 6) cho thống kê sự kiện.
  Lớp logic là coset của không gian hàng stabiliser trong ker Hz.
- **Decoder**: coset-MAP tối ưu, min-weight không tương quan (proxy
  MWPM), MAP dưới mô hình nhiễu lệch tham số, ensemble bỏ phiếu đa số.
- **Nhiễu**: flip i.i.d. tỉ lệ p; cộng cơ chế flip cặp ("hook") tỉ lệ q
  trên một ghép cặp rời nhau của qubit.
- **Chi phí thưa**: mô-men chính xác E[k], E[k²] của số detector bắn
  mỗi vòng (flip dữ liệu mới + hai lỗi đo), so quét dày m / m².
- **Streaming**: mã repetition, 120 vòng nhiễu hiện tượng học; decoder
  nhớ W syndrome gần nhất và sửa mỗi vòng (MAP tham lam theo hậu nghiệm
  của bộ nhớ, hoặc min-weight); so với chỉ đọc ở cuối và lịch sử đầy đủ.

## Phát hiện chính (kiểm chứng bằng test + benchmark)

- **Nhiễu i.i.d. thì MAP không thắng min-weight**: toric L=3, p=0,1%,
  1%, 5% lỗi logic MAP bằng đúng min-weight lexicographic (p=1%:
  0,002044); chỉ ở p=10% MAP mới nhỉnh hơn (0,225927 so 0,226108) và
  phá hòa ngẫu nhiên luôn tệ hơn phá hòa lexicographic. Suy biến
  (degeneracy) một mình không tạo mức giảm kiểu 68%.
- **Biết cấu trúc tương quan mới là nguồn thắng**: thêm flip cặp q=5%
  với p=1%: MAP giảm lỗi logic 76,48% trên repetition-7 (cặp kề) và
  41,94% trên toric-3 (cặp góc); p=0,1%, q=1%: giảm 89,48% và 51,61%.
  Nhưng q=p thì mức giảm sụp còn 0,49–0,93% — tương quan phải trội hơn
  nhiễu đơn mới đáng kể. MAP giả định q=0 cho đúng bằng lỗi min-weight:
  toàn bộ lợi thế nằm ở mô hình tương quan, không ở thuật toán tìm kiếm.
- **Lệch tham số tương quan thì bền, bỏ qua thì không**: toric-3
  p=1%, q=5%: MAP giả định q/2 cho lỗi bằng đúng MAP thật (0,043024),
  giả định 2q chỉ tệ hơn 1,9% tương đối (0,043841), còn giả định i.i.d.
  tệ như min-weight (0,074102). Ensemble 3 decoder (min-weight +
  MAP(q/2) + MAP(2q)) đạt đúng MAP tối ưu trong trường hợp này.
- **Sự kiện thưa thắng áp đảo ở p nhỏ, xói mòn nhanh khi p lớn**:
  toric-11 (121 detector) p=q=0,1%: E[k]=0,72, chi phí tuyến tính
  dày/thưa 167,5 lần, bậc hai (attention) 8.542,8 lần; p=1%: 17,52 và
  251,9 lần; p=5%: 4,27 và 17,6 lần; p=10%: 2,71 và 7,2 lần. BB
  [[72,12,6]] hàng trọng lượng 6 bắn nhiều hơn: p=1% E[k]=5,37/72,
  tuyến tính 13,40 lần, bậc hai 128,7 lần. Tỉ lệ E[k]/m chỉ phụ thuộc
  trọng lượng hàng và p, không phụ thuộc kích thước mã.
- **Streaming phải sửa liên tục; bộ nhớ ở readout gần như vô dụng**:
  repetition d=3, 120 vòng, p=q=1%: không sửa trong lúc chạy, nhớ
  W=6 syndrome cuối + syndrome cuối hoàn hảo vẫn lỗi 0,428266 (W=0:
  0,433770). Sửa mỗi vòng với bộ nhớ W=4: 0,093797; W=5: 0,093622.
- **Bộ nhớ nhiều hơn + sửa tham lam không đơn điệu**: cùng cấu hình,
  W=1 lỗi 0,126072 nhưng W=2 tệ hơn (0,139731), W=3 mới tốt hơn
  (0,110100). Khi lỗi đo trội (q=5p) bộ nhớ lại quyết định: W=1
  0,421024 → W=5 0,127117, và min-weight mỗi vòng sụp (0,424001 ở d=3;
  d=5: 0,487439 so MAP W=1 0,289836). Ở d=5, p=q=1%, MAP W=1
  (0,084661) thắng min-weight W=1 (0,160372) gần gấp đôi.
- **Lịch sử đầy đủ vẫn hơn cửa sổ tham lam**: T=6 vòng d=3 p=q=1%,
  tối ưu lịch sử đầy đủ 0,004582 so W=3 tham lam 0,005130 (+12%),
  W=1 0,006018 (+31%).
- **Số học abstract**: 120 vòng × 3,9–18,3 µs = 0,468–2,196 ms/shot.
  0,24 µs/qubit logic/vòng × 64 khối = 15,36 µs/vòng, nằm trong dải
  3,9–18,3; nếu chia thêm cho 12 qubit logic của BB [[72,12,6]] sẽ là
  0,020 µs/qubit logic/vòng — định nghĩa "per logical qubit" ở đây
  cần toàn văn để rõ.

## Chạy

```bash
python3 -m unittest discover -s tests   # 13 test
python3 benchmarks/benchmark.py          # 8 bảng
```

## English summary

Exact small-scale simulation of code-agnostic streaming QEC decoding,
inspired by the GSMD abstract (arXiv:2612.33981; abstract only).
Findings: under i.i.d. noise coset-MAP exactly ties min-weight decoding
on the L=3 toric code up to p=5%, so degeneracy alone cannot explain a
68% gain; knowing hook-pair correlations can (42–89% logical-error
reduction when pair flips dominate, collapsing to <1% when q=p, and
assuming q=0 reproduces min-weight exactly). Mismatched correlation
strength (q/2 or 2q) is nearly free, and a 3-decoder majority ensemble
recovers the optimum in the tested case. Sparse detector events give
167x linear / 8543x quadratic cost advantage at p=0.1% on toric-11,
eroding to 2.7x / 7.2x at p=10%; the real [[72,12,6]] BB code fires
more (weight-6 rows). A 120-round streaming decoder must correct
continuously: readout-only memory fails at 0.428 while W=4 greedy
correction reaches 0.094, greedy memory is non-monotone (W=2 worse
than W=1 at p=q), and min-weight-per-round collapses when measurement
errors dominate.

## Việc tiếp theo (v0.2)

Đọc toàn văn đối chiếu kiến trúc/định nghĩa chi phí; mã surface/color
khoảng cách 3 thật; decoder BP/Relay-BP thu nhỏ; commit trễ kiểu
sliding-window thay sửa tham lam mỗi vòng; nhiễu mạch SI1000 thu nhỏ
(cơ chế detector error model đầy đủ thay cặp hook rời nhau); ensemble
theo độ tin cậy thay bỏ phiếu đa số.
