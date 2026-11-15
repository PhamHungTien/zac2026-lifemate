"""Tạo dữ liệu SFT: mỗi mẫu train -> chuỗi hội thoại; chỉ tính loss trên các lượt assistant của yêu cầu cuối."""
import json, random, argparse
from common import load_split, load_catalog
from prompt import build_messages, fmt_call, fmt_result
from rename import augment

DONE = "Đã xong."
NOOP = "Không thực hiện thao tác nào."

def segments(item, catalog, user_texts, req_text, shuffle_tools_seed=None, rats=None):
    it = item
    if shuffle_tools_seed is not None:   # xáo thứ tự app để model không học thuộc vị trí
        it = json.loads(json.dumps(item)); rnd = random.Random(shuffle_tools_seed)
        apps = list(it["context"]["installed_apps"].items()); rnd.shuffle(apps)
        it["context"]["installed_apps"] = dict(apps)
    msgs = build_messages(it, catalog, user_texts, req_text)
    segs = [("".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs), 0)]
    calls = item["label"]["tool_calls"]; res = item["label"]["tool_results"]
    for i, c in enumerate(calls):
        segs.append(("<|im_start|>assistant\n", 0))
        th = f"<think>{rats[i]}</think>\n" if rats else ""
        segs.append((th + fmt_call(c) + "<|im_end|>", 1))
        if c["name"] == "sys.ask_missing_info":
            return segs
        segs.append(("\n<|im_start|>user\n" + fmt_result(res[i]) + "<|im_end|>\n", 0))
    segs.append(("<|im_start|>assistant\n", 0))
    th = f"<think>{rats[len(calls)]}</think>\n" if rats and len(rats) > len(calls) else ""
    segs.append((th + (DONE if calls else NOOP) + "<|im_end|>", 1))
    return segs

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--asr", nargs="*", default=[], help="các file json {audio: text} transcript ASR để trộn")
    ap.add_argument("--gold_copies", type=int, default=1); ap.add_argument("--aug_copies", type=int, default=0); ap.add_argument("--rationales"); ap.add_argument("--extra", nargs="*", default=[], help="file.jsonl:split[:variants] dữ liệu tổng hợp"); ap.add_argument("--extra_hist_asr", action="store_true"); ap.add_argument("--extra_dual", action="store_true", help="E9: ở chế độ hai transcript, bọc lời nói của dữ liệu --extra thành [chuẩn | chuẩn] (như dualgold)"); ap.add_argument("--hist_turns", default="", help="biến thể cho mẫu tạo từ các lượt lịch sử, vd asr+gold"); ap.add_argument("--variants", help="vd: asr:orig,gold:aug,asr:aug (ghi đè các tuỳ chọn khác)"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--aug_map", help="E16: json text->{para,P,G} (viết lại + kênh nhiễu ASR)"); ap.add_argument("--p_para", type=float, default=0.5); ap.add_argument("--p_noise", type=float, default=0.75)
    ap.add_argument("--asr2", help="transcript ASR thứ hai (Gipformer) -> nguồn 'dual' = hai bản nhận dạng ghi rõ nguồn (định dạng C); 'dualgold' = hai bản đều là transcript chuẩn")
    a = ap.parse_args()
    catalog, _ = load_catalog("train")
    A2 = json.load(open(a.asr2)) if a.asr2 else None
    if A2 is not None:
        import prompt as _pr; _pr.enable_dual()
    keep = set(open(a.ids).read().split())
    items = [x for x in load_split("train") if x["id"] in keep]
    items_all_for_hist = list(items)
    asrs = [json.load(open(p)) for p in a.asr]
    RAT = {}
    if a.rationales:
        for l in open(a.rationales, encoding="utf-8"):
            o = json.loads(l)
            if o.get("rationales"): RAT[o["id"]] = o["rationales"]
        items = [x for x in items if x["id"] in RAT]   # chỉ giữ mẫu có rationale hợp lệ
        print("có rationale:", len(items))
    out = []; k = 0
    if a.variants:
        A = {}
        for d in asrs: A.update(d)
        spec = [v.split(":") for v in a.variants.split(",")]
        for it in items:
            for src, nm in spec:
                k += 1
                if src in ("dual", "dualgold"):
                    import prompt as _pr
                    if src == "dual" and it["audio"] in A and it["audio"] in A2:
                        ut = [_pr.dual_text(A.get(h["audio"], h.get("audio_text", "")), A2.get(h["audio"], h.get("audio_text", ""))) for h in it["history"] if h["role"] == "user"]
                        rt = _pr.dual_text(A[it["audio"]], A2[it["audio"]])
                    else:
                        ut = [_pr.dual_text(h.get("audio_text", ""), h.get("audio_text", "")) for h in it["history"] if h["role"] == "user"]; rt = _pr.dual_text(it["audio_text"], it["audio_text"])
                elif src == "asr" and it["audio"] in A:
                    ut = [A.get(h["audio"], h.get("audio_text", "")) for h in it["history"] if h["role"] == "user"]; rt = A[it["audio"]]
                else:
                    ut = [h.get("audio_text", "") for h in it["history"] if h["role"] == "user"]; rt = it["audio_text"]
                if nm == "aug":
                    it2, cat2 = augment(it, catalog, random.Random(a.seed * 7919 + k))
                    out.append({"id": it["id"] + "_aug", "segments": segments(it2, cat2, ut, rt, shuffle_tools_seed=k, rats=RAT.get(it["id"]))})
                else:
                    out.append({"id": it["id"], "segments": segments(it, catalog, ut, rt, shuffle_tools_seed=k, rats=RAT.get(it["id"]))})
        items = []
    for it in items:
        variants = [([h.get("audio_text", "") for h in it["history"] if h["role"] == "user"], it["audio_text"])] * a.gold_copies
        for A in asrs:
            if it["audio"] in A:
                variants.append(([A.get(h["audio"], h.get("audio_text", "")) for h in it["history"] if h["role"] == "user"], A[it["audio"]]))
        for vi, (ut, rt) in enumerate(variants):
            k += 1
            out.append({"id": it["id"], "segments": segments(it, catalog, ut, rt, shuffle_tools_seed=a.seed * 100000 + k)})
            if vi == 0 or asrs:
                for j in range(a.aug_copies if vi == 0 else 0):
                    k += 1; rnd = random.Random(a.seed * 7919 + k)
                    it2, cat2 = augment(it, catalog, rnd)
                    out.append({"id": it["id"] + "_aug", "segments": segments(it2, cat2, ut, rt, shuffle_tools_seed=k)})
    # mẫu bổ sung từ các lượt trong lịch sử (nhãn gốc của BTC): ngữ cảnh = các lượt trước, mục tiêu = tool_calls của lượt assistant đó
    if a.hist_turns:
        A_all = {}
        for d in asrs: A_all.update(d)
        nh = 0
        for it in items_all_for_hist:
            H = it["history"]
            for k_, h in enumerate(H):
                if h["role"] != "assistant" or k_ == 0 or H[k_ - 1]["role"] != "user": continue
                sub = json.loads(json.dumps(it)); sub["history"] = H[:k_ - 1]
                calls = h.get("tool_calls") or []; res = h.get("tool_results") or []
                if len(res) < len(calls): continue
                sub["label"] = {"tool_calls": calls, "tool_results": res}
                for v in a.hist_turns.split("+"):
                    k += 1
                    users = [x for x in H[:k_] if x["role"] == "user"]
                    if v == "asr": texts = [A_all.get(x.get("audio"), x.get("audio_text", "")) for x in users]
                    else: texts = [x.get("audio_text", "") for x in users]
                    out.append({"id": it["id"] + f"_h{k_}", "segments": segments(sub, catalog, texts[:-1], texts[-1], shuffle_tools_seed=k)}); nh += 1
        print("mẫu từ lịch sử:", nh)
    # dữ liệu tổng hợp: lời yêu cầu cuối là văn bản sạch; lịch sử có thể dùng ASR của mẫu gốc
    A_all = {}
    for d in asrs: A_all.update(d)
    for spec in a.extra:
        parts = spec.split(":"); path, split = parts[0], parts[1]; var = (parts[2] if len(parts) > 2 else "orig").split("+")
        ecat, _ = load_catalog(split)
        n0 = len(out)
        for l in open(path, encoding="utf-8"):
            it = json.loads(l)
            ut_gold = [h.get("audio_text", "") for h in it["history"] if h["role"] == "user"]
            ut_asr = [A_all.get(h.get("audio"), h.get("audio_text", "")) for h in it["history"] if h["role"] == "user"]
            for v in var:
                k += 1
                ut = ut_asr if (a.extra_hist_asr and random.Random(k).random() < 0.5) else ut_gold
                rq = it["audio_text"]
                if a.extra_dual and A2 is not None:
                    import prompt as _pr
                    if a.aug_map:
                        if "_AM" not in globals(): globals()["_AM"] = json.load(open(a.aug_map, encoding="utf-8"))
                        rr = random.Random(a.seed * 1000003 + k)
                        def _aug(t, pp):
                            m = _AM.get(t)
                            if m and m.get("para") and rr.random() < pp: t = rr.choice(m["para"])
                            m2 = _AM.get(t)
                            if m2 and m2.get("N") and rr.random() < a.p_noise:
                                p_, g_ = rr.choice(m2["N"]); return _pr.dual_text(p_, g_)
                            return _pr.dual_text(t, t)
                        ut = [_aug(t, a.p_para * 0.6) for t in ut]; rq = _aug(rq, a.p_para)
                    else:
                        ut = [_pr.dual_text(t, t) for t in ut]; rq = _pr.dual_text(rq, rq)
                if v == "aug":
                    it2, cat2 = augment(it, ecat, random.Random(a.seed * 7919 + k))
                    out.append({"id": it["id"] + "_aug", "segments": segments(it2, cat2, ut, rq, shuffle_tools_seed=k)})
                else:
                    out.append({"id": it["id"], "segments": segments(it, ecat, ut, rq, shuffle_tools_seed=k)})
        print(f"extra {path}: +{len(out)-n0}")
    random.Random(a.seed).shuffle(out)
    with open(a.out, "w", encoding="utf-8") as f:
        for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(len(out), "examples ->", a.out)
