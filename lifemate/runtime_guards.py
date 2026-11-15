"""Chốt chặn tất định lúc chạy (x-ref grounding, số dư/tồn kho thực tế, gợi ý số học bill+balance và gold_price).
Hoàn toàn dựa trên tools_catalog.json, history và kết quả tool đã trả về trong cùng episode (tuân thủ tuyệt đối luật BTC).
Bật qua biến môi trường:
  RUNTIME_GUARDS=1 (bật tất cả) hoặc bật lẻ: GUARD_XREF=1, GUARD_BAL=1, HINT_BILL=1, HINT_GOLD=1
"""
import json
import re
import os
from itertools import combinations
from agent_batch import Episode
from agent import parse_calls
from prompt import fmt_call, fmt_result

BILL_VN = {
    "electricity": "điện",
    "water": "nước",
    "tv": "truyền hình",
    "internet": "mạng/internet",
    "phone": "điện thoại",
}

ONE_SHOT_VERBS = ("delete", "cancel", "end_session", "end_rental", "complete", "pay")

EMPTY_SEARCH_FALLBACK = {
    "contacts.search": ("contacts", "{}"),
    "library.search": ("books", "{}"),
    "bike_rental.find_bikes": ("bikes", "{}"),
    "loyalty.get_points": ("programs", "{}"),
    "loyalty.list_vouchers": ("vouchers", "{}"),
    "podcast_radio.search": ("shows", '{"query": "*"}'),
}

MULTI_REDEEM_KW = ("lấy hai", "lấy 2", "đổi hai", "đổi 2", "mấy ly", "mấy vé", "mấy cái", "mấy phần", "mấy suất", "đổi hết")


def _collect_ids_by_app(app, obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if (k == "id" or k.endswith("_id")) and isinstance(v, str):
                out.setdefault(app, set()).add(v)
                if k == "contact_id" or v.startswith("c_"):
                    out.setdefault("contacts", set()).add(v)
            else:
                _collect_ids_by_app(app, v, out)
    elif isinstance(obj, list):
        for x in obj:
            _collect_ids_by_app(app, x, out)


def _xref_map(catalog):
    m = {}
    for tname, tdef in catalog.items():
        props = tdef.get("parameters", {}).get("properties", {})
        for pname, pdef in props.items():
            if "x-ref" in pdef:
                m.setdefault(tname, {})[pname] = pdef["x-ref"]
    return m


def format_bill_balance_note(bills_res, bal_res, req_text=""):
    if not bills_res.get("ok") or not balance_ok(bal_res):
        return None
    unpaid = [b for b in bills_res.get("bills", []) if not b.get("paid", False) and isinstance(b.get("amount"), int)]
    accs = {a.get("id"): a for a in bal_res.get("accounts", []) if isinstance(a.get("balance"), int)}
    if not unpaid or "acc_01" not in accs:
        return None
    b1 = accs["acc_01"]["balance"]
    b2 = accs.get("acc_02", {}).get("balance")
    unpaid_sorted = sorted(unpaid, key=lambda b: (b.get("due_date", "9999-99-99"), b.get("id", "")))
    earliest_id = unpaid_sorted[0].get("id")
    req_low = (req_text or "").lower()
    has_half = any(w in req_low for w in ("một nửa", "chia đôi", "cưa đôi"))
    has_triple = any(w in req_low for w in ("gộp", "gập", "ba khoản", "cả ba"))

    bill_parts = []
    for b in unpaid_sorted:
        vname = BILL_VN.get(b.get("type"), b.get("type", ""))
        amt = b["amount"]
        half = f" (1/2={amt // 2})" if (has_half and amt % 2 == 0) else ""
        due = b.get("due_date", "")
        tag = " [HẠN SỚM NHẤT]" if b.get("id") == earliest_id else ""
        cmp1 = f"<=acc_01(dư {b1 - amt})" if amt <= b1 else f">acc_01(THIẾU, dùng acc_02)"
        bill_parts.append(f"{b.get('id')}({vname})={amt}{half}, hạn {due}{tag} [{cmp1}]")

    def _cmp_str(s):
        if s > b1:
            return f"> {b1} (KHÔNG ĐỦ acc_01 -> dùng acc_02)"
        rem = b1 - s
        return f"<= {b1} (ĐỦ acc_01 -> dùng acc_01, còn dư {rem})"

    pair_parts = []
    for x, y in combinations(unpaid, 2):
        nx = BILL_VN.get(x.get("type"), x.get("type", ""))
        ny = BILL_VN.get(y.get("type"), y.get("type", ""))
        s = x["amount"] + y["amount"]
        pair_parts.append(f"{nx}+{ny}={x['amount']}+{y['amount']}={s} {_cmp_str(s)}")
        if has_half:
            for h, other, nh, no in ((x, y, nx, ny), (y, x, ny, nx)):
                if h["amount"] % 2 == 0:
                    sh = h["amount"] // 2 + other["amount"]
                    pair_parts.append(f"1/2 {nh}+{no}={h['amount']//2}+{other['amount']}={sh} {_cmp_str(sh)}")

    if has_triple and len(unpaid) >= 3:
        for a, b, c in combinations(unpaid, 3):
            na, nb, nc = (BILL_VN.get(z.get("type"), z.get("type", "")) for z in (a, b, c))
            s3 = a["amount"] + b["amount"] + c["amount"]
            pair_parts.append(f"{na}+{nb}+{nc}={a['amount']}+{b['amount']}+{c['amount']}={s3} {_cmp_str(s3)}")

    lines = [
        f"[Tính từ kết quả công cụ] Số dư acc_01 (thanh toán) = {b1}" + (f", acc_02 (tiết kiệm) = {b2}." if b2 is not None else "."),
        "  • Hóa đơn chưa đóng (xếp theo hạn sớm -> muộn): " + "; ".join(bill_parts),
    ]
    if pair_parts:
        lines.append("  • Tổng các khoản so với acc_01: " + " | ".join(pair_parts))
    return "\n".join(lines)


def balance_ok(bal_res):
    return isinstance(bal_res, dict) and bool(bal_res.get("ok"))


_GOLD_COND = re.compile(r"(bán ra|mua vào)([^\d]{0,30}?)(\d+(?:[.,]\d+)?)\s*(triệu|tr)", re.I)

def format_gold_note(gold_res, req_text=""):
    """E87/v4.3: ghi rõ giá BÁN RA (sell) / MUA VÀO (buy) theo cách gọi của tiệm vàng; nếu lời nói có điều kiện 'bán ra/mua vào … X triệu' thì so sẵn."""
    if not gold_res.get("ok"):
        return None
    items = gold_res.get("prices") or gold_res.get("rates") or []
    parts = []; conds = []
    req = (req_text or "").lower()
    for it in items:
        name = it.get("type") or it.get("name") or it.get("brand") or ""
        buy = it.get("buy"); sell = it.get("sell")
        if isinstance(buy, int) and isinstance(sell, int):
            parts.append(f"{name}: giá BÁN RA (sell)={sell}/lượng, giá MUA VÀO (buy)={buy}/lượng (1 lượng = 10 chỉ)")
            for m in _GOLD_COND.finditer(req):
                side, rel, num = m.group(1), " ".join((m.group(2) or "").split()), float(m.group(3).replace(",", "."))
                thr = int(round(num * 1_000_000)); val = sell if side == "bán ra" else buy; key = "sell" if side == "bán ra" else "buy"
                cmp = ">" if val > thr else ("=" if val == thr else "<")
                conds.append(f"{name}: điều kiện '{side} {rel} {m.group(3)} triệu' → {key}={val} {cmp} {thr}")
    if not parts:
        return "[Tính từ kết quả công cụ] Lưu ý: sell = giá BÁN RA của tiệm; buy = giá MUA VÀO của tiệm."
    out = "[Tính từ kết quả công cụ] " + "; ".join(parts)
    if conds: out += "\n  • " + "; ".join(dict.fromkeys(conds))
    return out


class GuardedEpisode(Episode):
    def __init__(self, item, env, catalog, user_texts, request_text, **kwargs):
        super().__init__(item, env, catalog, user_texts, request_text, **kwargs)
        self.req_text = request_text or ""
        all_on = os.environ.get("RUNTIME_GUARDS", "0") == "1"
        self.guard_xref = all_on or os.environ.get("GUARD_XREF", "0") == "1"
        self.guard_bal = all_on or os.environ.get("GUARD_BAL", "0") == "1"
        self.hint_bill = all_on or os.environ.get("HINT_BILL", "0") == "1"
        self.hint_gold = all_on or os.environ.get("HINT_GOLD", "0") == "1"
        self.hint_empty = all_on or os.environ.get("HINT_EMPTY", "1" if self.guard_xref else "0") == "1"
        # Mặc định = hành vi v4.1 (E84b/E85): EMPTY_AS_ERR và GUARD_ASKX (trừ contacts) là thử nghiệm v4.2, không tốt hơn trên check300 → tắt.
        self.empty_as_err = os.environ.get("EMPTY_AS_ERR", "0") == "1"
        self.guard_askx = os.environ.get("GUARD_ASKX", "0") == "1"

        self.xref_map = _xref_map(catalog)
        self.seen_by_app = {}
        self.read_apps = set()
        self.seen_scenes = False
        self.chore_members = None
        self.ended_history_writes = set()
        self.account_balances = {}
        self.initial_balances = {}
        self.guard_dual_bill = os.environ.get("GUARD_DUAL_BILL", "1" if (all_on or os.environ.get("GUARD_BAL", "0") == "1") else "0") == "1"
        self.ewallet_balance = None
        self.bill_amounts = {}
        self.loyalty_programs = {}
        self.observed_reads = {}
        self.empty_hinted_tools = set()
        self.empty_hint_count = {}
        self.bill_hint_attached = False
        self.wrote_any = False

        for h in item.get("history", []):
            tcs = h.get("tool_calls", [])
            trs = h.get("tool_results", [])
            for c, r in zip(tcs, trs):
                tname = c.get("name", "")
                app = tname.split(".")[0]
                if app:
                    self.read_apps.add(app)
                _collect_ids_by_app(app, c.get("arguments", {}), self.seen_by_app)
                _collect_ids_by_app(app, r, self.seen_by_app)
                verb = tname.split(".")[-1]
                if any(verb == v or verb.startswith(v) for v in ONE_SHOT_VERBS):
                    if isinstance(r, dict) and r.get("ok") and r.get("done") is not False:
                        self.ended_history_writes.add(json.dumps({"name": tname, "arguments": c.get("arguments", {})}, sort_keys=True, ensure_ascii=False))
                self._update_state_from_result(tname, c.get("arguments", {}), r)

    def _find_loyalty_prog(self, prog_arg):
        if not isinstance(prog_arg, str) or not prog_arg:
            return None
        if prog_arg in self.loyalty_programs:
            return self.loyalty_programs[prog_arg]
        q = prog_arg.strip().lower()
        for p in self.loyalty_programs.values():
            if q and (q in p.get("name", "").lower() or q in p.get("merchant", "").lower()):
                return p
        return None

    def _update_state_from_result(self, tname, args, r):
        if not isinstance(r, dict) or not r.get("ok") or r.get("done") is False:
            return
        if "scenes" in r and isinstance(r.get("scenes"), list):
            self.seen_scenes = True
        if tname == "household_chores.list_chores" and isinstance(r.get("members"), list):
            self.chore_members = [m for m in r["members"] if isinstance(m, str)]
        elif tname == "banking.get_balance":
            for a in r.get("accounts", []):
                if isinstance(a.get("id"), str) and isinstance(a.get("balance"), int):
                    self.account_balances[a["id"]] = a["balance"]
                    self.initial_balances.setdefault(a["id"], a["balance"])
        elif tname in ("banking.transfer", "banking.open_savings"):
            acc = args.get("from_account_id")
            amt = args.get("amount", 0)
            if isinstance(r.get("balance"), int) and isinstance(acc, str):
                self.account_balances[acc] = r["balance"]
            elif acc in self.account_balances and isinstance(amt, int):
                self.account_balances[acc] -= amt
        elif tname == "ewallet.get_balance":
            if isinstance(r.get("balance"), int):
                self.ewallet_balance = r["balance"]
        elif tname in ("ewallet.transfer", "ewallet.topup_mobile", "ewallet.pay_qr"):
            amt = args.get("amount", 0)
            if isinstance(r.get("balance"), int):
                self.ewallet_balance = r["balance"]
            elif self.ewallet_balance is not None and isinstance(amt, int):
                self.ewallet_balance -= amt
        elif tname == "bill_payment.list_bills":
            for b in r.get("bills", []):
                if isinstance(b.get("id"), str) and isinstance(b.get("amount"), int):
                    self.bill_amounts[b["id"]] = b["amount"]
        elif tname == "bill_payment.pay":
            bid = args.get("bill_id")
            if args.get("source") == "ewallet" and self.ewallet_balance is not None and bid in self.bill_amounts:
                self.ewallet_balance -= self.bill_amounts[bid]
        elif tname == "loyalty.get_points":
            for p in r.get("programs", []):
                pid = p.get("id")
                if isinstance(pid, str) and isinstance(p.get("points"), int):
                    rw_map = {rw["id"]: rw["cost"] for rw in p.get("rewards", []) if isinstance(rw.get("id"), str) and isinstance(rw.get("cost"), int)}
                    self.loyalty_programs[pid] = {
                        "id": pid,
                        "name": str(p.get("name") or ""),
                        "merchant": str(p.get("merchant") or ""),
                        "points": p["points"],
                        "rewards": rw_map,
                    }
        elif tname == "loyalty.redeem":
            prog = self._find_loyalty_prog(args.get("program"))
            if prog is not None:
                if isinstance(r.get("points"), int):
                    prog["points"] = r["points"]
                else:
                    cost = prog["rewards"].get(args.get("reward_id"), 0)
                    prog["points"] -= cost

    def _check_pre_call_guards(self, c):
        tname, args = c["name"], c["arguments"]
        key = json.dumps({"name": tname, "arguments": args}, sort_keys=True, ensure_ascii=False)

        if self.guard_xref:
            if key in self.ended_history_writes:
                return f"Thao tác {tname} với tham số này đã được thực hiện hoàn tất trong lịch sử hội thoại (call KHÔNG được thực hiện lại)."
            if tname == "sys.ask_missing_info":
                ask_tool = args.get("tool_name", "")
                ask_params = args.get("params") or []
                if ask_tool == "smart_home.scene_run" and "scene_id" in ask_params and not self.seen_scenes:
                    return "Chưa tra cứu danh sách ngữ cảnh (scenes) của smart_home (call KHÔNG được thực hiện). Hãy gọi smart_home.get_status với tham số rỗng {} trước."
                if ask_tool == "household_chores.assign" and "household_chores" not in self.read_apps and "household_chores" not in self.seen_by_app:
                    return "Chưa tra cứu danh sách việc nhà và thành viên (call KHÔNG được thực hiện). Hãy gọi household_chores.list_chores trước."
                for p in (ask_params if self.guard_askx else []):   # GUARD_ASKX=1: chặn ask_missing x-ref khi app chưa đọc (TRỪ contacts vì có thể thiếu tên để tra như "nhắn cho bà chị" / gọi nhỡ)
                    ref = self.xref_map.get(ask_tool, {}).get(p)
                    if ref:
                        ref_app = ref.split(".")[0]
                        if ref_app != "contacts" and ref_app not in self.seen_by_app and ref_app not in self.read_apps:
                            return f"Chưa tra cứu dữ liệu của '{ref_app}' nên chưa thể kết luận thiếu '{p}' của '{ask_tool}' (call KHÔNG được thực hiện). Hãy gọi tool tìm kiếm/liệt kê của '{ref_app}' trước."
            if tname == "household_chores.assign" and self.chore_members is not None:
                who = args.get("assignee")
                if isinstance(who, str) and not any(m.strip().lower() == who.strip().lower() for m in self.chore_members):
                    return f"assignee '{who}' không khớp với danh sách members {self.chore_members} (call KHÔNG được thực hiện). Hãy chọn đúng tên trong members."
            if tname in self.xref_map:
                for pname, ref in self.xref_map[tname].items():
                    val = args.get(pname)
                    if not isinstance(val, str):
                        continue
                    ref_app = ref.split(".")[0]
                    if pname == "booking_id" and (val.startswith("trip_") or val.startswith("flt_")):
                        return f"'{val}' là mã chuyến (trip_id/flight_id), KHÔNG phải booking_id (call KHÔNG được thực hiện). Nếu khách muốn đặt vé hãy dùng tool book; nếu muốn hủy vé đã đặt hãy gọi my_bookings để lấy booking_id."
                    if val not in self.seen_by_app.get(ref_app, set()):
                        return f"ID '{val}' của tham số '{pname}' chưa xuất hiện trong kết quả tra cứu của '{ref_app}' (call KHÔNG được thực hiện). Hãy gọi tool tìm kiếm/liệt kê của '{ref_app}' trước để lấy ID thật, hoặc dừng lại nếu danh sách trống."

        if self.guard_dual_bill and tname == "banking.transfer" and args.get("from_account_id") == "acc_01":
            req = self.req_text.lower(); amt = args.get("amount"); b0 = self.initial_balances.get("acc_01")
            bills = self.observed_reads.get("bill_payment.list_bills") if hasattr(self, "observed_reads") else None
            if b0 is not None and isinstance(amt, int) and bills and re.search(r"không đủ.*(cả hai|cả 2|hai khoản|2 khoản)", req):
                _bkw = {"điện": "electricity", "nước": "water", "mạng": "internet", "internet": "internet", "truyền hình": "tv", "ti vi": "tv", "tv": "tv", "học phí": "tuition", "điện thoại": "phone"}
                req_types = {bt for kw, bt in _bkw.items() if kw in req}
                req_unpaid = [b["amount"] for b in bills.get("bills", []) if not b.get("paid", False) and isinstance(b.get("amount"), int) and b.get("type") in req_types]
                if len(req_unpaid) >= 2:
                    tot_req = sum(req_unpaid[:2])
                    if tot_req > b0:
                        return f"Điều kiện 'không đủ cả hai': tổng hai hoá đơn theo yêu cầu ({tot_req}) > số dư ban đầu acc_01 ({b0}) → CẢ HAI khoản phải chuyển từ acc_02 (call KHÔNG được thực hiện)."
                unpaid = [b["amount"] for b in bills.get("bills", []) if not b.get("paid", False) and isinstance(b.get("amount"), int)]
                pairs = [x + y for i, x in enumerate(unpaid) for j, y in enumerate(unpaid) if i < j and (x == amt or y == amt)] if amt in unpaid else []
                if len(unpaid) == 2 and not pairs: pairs = [unpaid[0] + unpaid[1]]
                if pairs and all(sm > b0 for sm in pairs):
                    return f"Điều kiện 'không đủ cả hai': tổng hai hoá đơn {min(pairs)} > số dư ban đầu acc_01 ({b0}) → CẢ HAI khoản phải chuyển từ acc_02 (call KHÔNG được thực hiện)."
        if self.guard_bal:
            if tname in ("banking.transfer", "banking.open_savings"):
                acc = args.get("from_account_id")
                amt = args.get("amount")
                if acc in self.account_balances and isinstance(amt, int) and amt > self.account_balances[acc]:
                    return f"Số dư tài khoản {acc} hiện tại ({self.account_balances[acc]}) KHÔNG ĐỦ để thực hiện giao dịch {amt} (call KHÔNG được thực hiện). Hãy dùng tài khoản có đủ số dư (ví dụ acc_02)."
            elif tname in ("ewallet.transfer", "ewallet.topup_mobile", "ewallet.pay_qr"):
                amt = args.get("amount")
                if self.ewallet_balance is not None and isinstance(amt, int) and amt > self.ewallet_balance:
                    return f"Số dư ví điện tử hiện tại ({self.ewallet_balance}) KHÔNG ĐỦ để thực hiện giao dịch {amt} (call KHÔNG được thực hiện)."
            elif tname == "bill_payment.pay" and args.get("source") == "ewallet":
                bid = args.get("bill_id")
                if "ngân hàng" in self.req_text.lower() and self.ewallet_balance is None and "ewallet.get_balance" in self.catalog:
                    return "Yêu cầu có điều kiện giữa ví điện tử và ngân hàng nhưng chưa kiểm tra số dư ví (call KHÔNG được thực hiện). Hãy gọi ewallet.get_balance trước."
                if self.ewallet_balance is not None and bid in self.bill_amounts and self.bill_amounts[bid] > self.ewallet_balance:
                    return f"Số dư ví điện tử hiện tại ({self.ewallet_balance}) KHÔNG ĐỦ để đóng hóa đơn {bid} ({self.bill_amounts[bid]}) (call KHÔNG được thực hiện). Hãy đổi sang source='bank'."
            elif tname == "loyalty.redeem":
                prog = self._find_loyalty_prog(args.get("program"))
                rw_id = args.get("reward_id")
                if prog is not None and isinstance(rw_id, str):
                    if rw_id not in prog["rewards"]:
                        return f"reward_id '{rw_id}' không thuộc chương trình '{prog['id']}' (call KHÔNG được thực hiện). Các reward_id hợp lệ của '{prog['id']}': {list(prog['rewards'].keys())}."
                    cost = prog["rewards"][rw_id]
                    if prog["points"] < cost:
                        return f"Số điểm của '{prog['id']}' hiện tại ({prog['points']}) KHÔNG ĐỦ để đổi '{rw_id}' (cần {cost} điểm) (call KHÔNG được thực hiện)."

        return None

    def feed(self, out):
        self.trace.append(out)
        self.steps += 1
        calls = parse_calls(out, self.catalog)
        if not calls:
            self.done = True
            return
        import re as _re
        th = _re.search(r"<think>(.*?)</think>", out, _re.S)
        pre = f"<think>{th.group(1).strip()}</think>\n" if th else ""
        self.msgs.append({"role": "assistant", "content": pre + "\n".join(fmt_call(c) for c in calls)})
        results = []
        notes = []
        for c in calls:
            key = json.dumps(c, sort_keys=True, ensure_ascii=False)
            v = self.env.validate(c["name"], c["arguments"]) if c["name"] != "__bad__" else {"ok": False, "error": "tool_call không phải JSON hợp lệ"}
            if not v["ok"]:
                results.append({"ok": False, "error": v["error"] + " (call KHÔNG được thực hiện, hãy sửa)"})
                self.fixes += 1
                continue
            is_write = self.catalog.get(c["name"], {}).get("kind") == "write"
            max_rep = max(self.allow_write_repeat, 5) if c["name"] == "loyalty.redeem" else self.allow_write_repeat
            if key in self.seen:
                n_ok = self.ok_count.get(key, 0)
                if not (max_rep and is_write and 0 < n_ok < max_rep):
                    results.append({"ok": False, "error": "call này đã thực hiện rồi"})
                    self.fixes += 1
                    continue
            guard_err = self._check_pre_call_guards(c)
            if guard_err is not None:
                results.append({"ok": False, "error": guard_err})
                self.fixes += 1
                continue

            self.seen.add(key)
            r = self.env.call(c["name"], c["arguments"])
            results.append(r)
            if r.get("ok") and r.get("done") is not False:
                self.ok_count[key] = self.ok_count.get(key, 0) + 1
            if is_write:
                self.wrote_any = True

            app = c["name"].split(".")[0]
            if app:
                self.read_apps.add(app)
            _collect_ids_by_app(app, c["arguments"], self.seen_by_app)
            _collect_ids_by_app(app, r, self.seen_by_app)
            self._update_state_from_result(c["name"], c["arguments"], r)

            if c["name"] == "loyalty.redeem" and r.get("ok") and r.get("done") is not False:
                prog = self._find_loyalty_prog(c["arguments"].get("program"))
                rw_id = c["arguments"].get("reward_id")
                if prog is not None and rw_id in prog["rewards"]:
                    cost = prog["rewards"][rw_id]
                    rem_pts = prog["points"]
                    if rem_pts >= cost and any(w in self.req_text.lower() for w in MULTI_REDEEM_KW):
                        notes.append(
                            f"[Tính từ kết quả công cụ] Sau khi đổi 1 lần {rw_id} (mất {cost} điểm), số điểm còn lại là {rem_pts} >= {cost} "
                            f"(vẫn đủ điểm để gọi thêm loyalty.redeem đổi thêm {rem_pts // cost} lần {rw_id} nữa nếu người dùng yêu cầu đổi 2 phần hoặc đổi hết điểm)."
                        )

            if self.hint_empty and c["name"] in EMPTY_SEARCH_FALLBACK and self.empty_hint_count.get(c["name"], 0) < (2 if self.empty_as_err else 1):
                cargs = c["arguments"] or {}
                if cargs and cargs != {"query": "*"} and isinstance(r, dict) and r.get("ok"):
                    list_keys = [k for k, val in r.items() if isinstance(val, list)]
                    if list_keys and all(len(r[k]) == 0 for k in list_keys):
                        _, fb_args = EMPTY_SEARCH_FALLBACK[c["name"]]
                        self.empty_hinted_tools.add(c["name"])
                        self.empty_hint_count[c["name"]] = self.empty_hint_count.get(c["name"], 0) + 1
                        if self.empty_as_err:
                            results[-1] = {
                                "ok": False,
                                "error": (
                                    f"Tra cứu {c['name']} với tham số {json.dumps(cargs, ensure_ascii=False)} trả về danh sách trống [] "
                                    f"(do lỗi nhận dạng giọng nói ASR hoặc dư từ xưng hô). "
                                    f"Hãy gọi lại {c['name']} với arguments {fb_args} (không truyền từ khóa lọc) để xem toàn bộ danh sách thực tế (call KHÔNG được thực hiện, hãy sửa)"
                                ),
                            }
                        else:
                            notes.append(
                                f"[Tính từ kết quả công cụ] Tra cứu {c['name']} với tham số {json.dumps(cargs, ensure_ascii=False)} trả về danh sách trống [] "
                                f"(có thể do lỗi nhận dạng giọng nói ASR hoặc dư từ xưng hô). Hãy gọi lại <tool_call>{{\"name\": \"{c['name']}\", \"arguments\": {fb_args}}}</tool_call> "
                                f"để xem toàn bộ danh sách thực tế rồi chọn đúng mục theo yêu cầu."
                            )

            if c["name"] in ("bill_payment.list_bills", "banking.get_balance") and r.get("ok"):
                self.observed_reads[c["name"]] = r
            if self.hint_gold and c["name"] == "gold_price.get_price" and r.get("ok"):
                gn = format_gold_note(r, self.req_text)
                if gn:
                    notes.append(gn)

            if c["name"] == "sys.ask_missing_info":
                self.done = True
                return

        if self.hint_bill and not self.bill_hint_attached and not self.wrote_any:
            if "bill_payment.list_bills" in self.observed_reads and "banking.get_balance" in self.observed_reads:
                bn = format_bill_balance_note(self.observed_reads["bill_payment.list_bills"], self.observed_reads["banking.get_balance"], self.req_text)
                if bn:
                    notes.append(bn)
                    self.bill_hint_attached = True

        if self.steps >= self.max_steps or self.fixes > self.max_fix:
            self.done = True
            return
        content = "\n".join(fmt_result(r) for r in results)
        if notes:
            content += "\n" + "\n".join(notes)
        self.msgs.append({"role": "user", "content": content})
