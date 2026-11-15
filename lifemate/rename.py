"""Tăng cường dữ liệu: đổi tên nhất quán app / tool / tham số trong 1 mẫu (schema + lịch sử + đáp án)
để model học ĐỌC schema thay vì học thuộc tên -> tổng quát hoá cho app chưa từng thấy."""
import json, random, re, copy

VERB = {"list": ["get_list", "list_all", "show", "fetch_all"], "search": ["find", "lookup", "query"], "create": ["add", "new", "make"],
        "add": ["create", "insert", "put"], "cancel": ["abort", "revoke"], "get": ["fetch", "read", "retrieve"], "delete": ["remove", "drop", "erase"],
        "remove": ["delete", "drop"], "update": ["edit", "modify", "change"], "send": ["post", "deliver"], "book": ["reserve", "order"],
        "reserve": ["book", "hold"], "set": ["update", "change", "configure"], "start": ["begin", "run", "launch"], "stop": ["halt", "end", "terminate"],
        "play": ["start", "stream"], "status": ["state", "info"], "read": ["view", "open", "get"], "pay": ["settle", "checkout"], "transfer": ["send_money", "move"],
        "call": ["dial", "ring"], "control": ["command", "operate"], "complete": ["finish", "done", "mark_done"], "balance": ["funds", "money"],
        "price": ["quote", "rate"], "events": ["schedule", "agenda"], "event": ["appointment", "meeting"], "recent": ["latest", "last"], "join": ["enter", "attend"],
        "schedule": ["plan", "arrange"], "log": ["record", "track"], "redeem": ["claim", "use"], "archive": ["store", "file"], "reply": ["respond", "answer"],
        "track": ["follow", "trace"], "find": ["search", "locate"], "open": ["create", "start"], "check": ["verify", "inspect"], "alert": ["alarm", "warning"],
        "alerts": ["warnings", "alarms"], "convert": ["transform", "change"], "calculate": ["compute", "eval"], "translate": ["convert"]}
PARAM = {"time": ["at", "datetime", "when"], "date": ["day", "on_date"], "amount": ["money", "value", "sum"], "query": ["q", "keyword", "text"],
         "content": ["text", "message"], "title": ["name", "heading"], "type": ["kind", "category"], "limit": ["max_results", "top_k", "count"],
         "mode": ["setting", "preset"], "label": ["tag", "caption"], "action": ["op", "command"], "power": ["state", "on_off"], "start": ["begin", "start_time"],
         "end": ["finish", "end_time"], "location": ["place", "where"], "body": ["text", "content"], "note": ["memo", "remark"], "repeat": ["recurrence", "frequency"],
         "enabled": ["active", "is_on"], "phone": ["phone_no", "msisdn"], "phone_number": ["phone_no", "number"], "to": ["recipient", "to_addr"], "subject": ["topic", "title"],
         "attendees": ["participants", "guests"], "near": ["around", "nearby"], "origin": ["from", "source"], "destination": ["to", "target"], "address": ["addr", "location"],
         "payment": ["pay_method", "payment_method"], "pickup": ["pickup_point", "from"], "dropoff": ["dropoff_point", "to"], "vehicle": ["vehicle_type", "car_type"],
         "passengers": ["num_people", "pax"], "name": ["title", "item_name"], "volume": ["vol", "level"], "channel": ["station", "ch"], "minutes": ["mins", "duration"],
         "room": ["area", "space"], "floor": ["level", "storey"], "brightness": ["light_level", "dim"], "color": ["colour", "hue"], "speed": ["level", "fan_speed"],
         "temperature": ["temp", "degrees"], "date_from": ["from_date", "start_date"], "date_to": ["to_date", "end_date"], "quantity": ["qty", "count"], "items": ["products", "lines"]}
APP_SUFFIX = ["_app", "_pro", "_plus", "_hub", "_go", "_vn", "_lite", "_center"]
APP_SYN = {"smart_home": ["home_iot", "nha_thong_minh", "home_control"], "banking": ["bank", "ngan_hang", "mobile_bank"], "ewallet": ["wallet", "vi_dien_tu", "epay"],
           "contacts": ["phonebook", "danh_ba", "address_book"], "calendar": ["schedule", "lich", "agenda"], "reminders": ["reminder", "nhac_viec", "todo_alerts"],
           "alarm": ["clock", "bao_thuc", "alarm_clock"], "sms": ["messages", "tin_nhan", "text_msg"], "chat_ott": ["messenger", "chat_app", "zalo_chat"],
           "email": ["mail", "inbox", "gmail_like"], "phone": ["dialer", "calls", "telephone"], "weather": ["forecast", "thoi_tiet", "meteo"],
           "food_delivery": ["food_order", "giao_do_an", "eats"], "ride_hailing": ["ride", "taxi", "dat_xe"], "bill_payment": ["bills", "hoa_don", "utility_pay"],
           "music": ["songs", "nhac", "music_player"], "tv": ["television", "smart_tv", "tivi"], "notes": ["notebook", "ghi_chu", "memo"], "tasks": ["todo", "cong_viec", "task_list"],
           "maps": ["navigation", "ban_do", "map"], "flights": ["airline", "ve_may_bay", "air_tickets"], "shopping_list": ["groceries_list", "danh_sach_mua", "buy_list"]}

def _tok_rename(s, table, rnd, p=0.7):
    toks = s.split("_"); out = []
    for t in toks:
        out.append(rnd.choice(table[t]) if t in table and rnd.random() < p else t)
    r = "_".join(out)
    return r

def make_maps(app_ids, catalog, rnd, p_app=0.8):
    amap, tmap, pmap = {}, {}, {}
    used_apps = set(app_ids)
    for a in app_ids:
        if a == "sys" or rnd.random() > p_app: amap[a] = a; continue
        cands = APP_SYN.get(a, []) + [a + rnd.choice(APP_SUFFIX), "my_" + a]
        n = rnd.choice(cands)
        if n in used_apps: n = a + "_x"
        amap[a] = n; used_apps.add(n)
    for name, t in catalog.items():
        a, v = name.split(".", 1)
        if a not in amap: continue
        if a == "sys": tmap[name] = name; pmap[name] = {p: p for p in t["parameters"].get("properties", {})}; continue
        nv = v
        if rnd.random() < 0.6:
            nv = _tok_rename(v, VERB, rnd)
            if "_" in nv and rnd.random() < 0.3:   # light_set -> set_light
                parts = nv.split("_"); nv = "_".join(parts[1:] + parts[:1])
        tmap[name] = f"{amap[a]}.{nv}"
        props = list(t["parameters"].get("properties", {}))
        pm = {}; taken = set()
        for p in props:
            np_ = _tok_rename(p, PARAM, rnd, p=0.5) if rnd.random() < 0.6 else p
            if np_ in taken or (np_ in props and np_ != p): np_ = p
            pm[p] = np_; taken.add(np_)
        pmap[name] = pm
    # tránh trùng tên tool trong cùng app
    seen = {}
    for k, v in list(tmap.items()):
        if v in seen.values(): tmap[k] = v + "_2"
        seen[k] = tmap[k]
    return amap, tmap, pmap

def _sub_text(s, amap, tmap):
    if not isinstance(s, str): return s
    for old in sorted(tmap, key=len, reverse=True):
        if tmap[old] != old: s = re.sub(r"(?<![\w.])" + re.escape(old) + r"(?![\w])", tmap[old], s)
    for old in sorted(amap, key=len, reverse=True):
        if amap[old] != old: s = re.sub(r"(?<![\w])" + re.escape(old) + r"\.(?=[a-z_]+)", amap[old] + ".", s)
    return s

def rename_tool(t, amap, tmap, pmap):
    t2 = copy.deepcopy(t); n = t["name"]; pm = pmap[n]
    t2["name"] = tmap[n]; t2["app"] = amap.get(t["app"], t["app"])
    t2["description"] = _sub_text(t["description"], amap, tmap)
    P = t2["parameters"]
    if "properties" in P:
        P["properties"] = {pm[k]: v for k, v in P["properties"].items()}
        for v in P["properties"].values():
            if "description" in v: v["description"] = _sub_text(v["description"], amap, tmap)
            if "x-ref" in v: v["x-ref"] = _sub_text(v["x-ref"] + ".", amap, tmap)[:-1] if False else ".".join([amap.get(v["x-ref"].split(".")[0], v["x-ref"].split(".")[0])] + v["x-ref"].split(".")[1:])
    if "required" in P: P["required"] = [pm.get(r, r) for r in P["required"]]
    if "x-one-of" in P: P["x-one-of"] = [[pm.get(r, r) for r in g] for g in P["x-one-of"]]
    if t2.get("returns"): t2["returns"] = _sub_text(t2["returns"], amap, tmap)
    return t2

def rename_call(c, amap, tmap, pmap):
    n = c["name"]
    if n not in tmap: return c
    args = {pmap[n].get(k, k): v for k, v in (c.get("arguments") or {}).items()}
    if n == "sys.ask_missing_info":
        tn = args.get("tool_name")
        if tn in tmap:
            args["params"] = [pmap[tn].get(p, p) for p in args.get("params", [])]
            args["tool_name"] = tmap[tn]
    return {"name": tmap[n], "arguments": args}

def augment(item, catalog, rnd, p_app=0.8):
    apps = list(item["context"]["installed_apps"]) + ["sys"]
    sub = {n: t for n, t in catalog.items() if n.split(".")[0] in apps}
    amap, tmap, pmap = make_maps(apps, sub, rnd, p_app)
    cat2 = {tmap[n]: rename_tool(t, amap, tmap, pmap) for n, t in sub.items()}
    it = copy.deepcopy(item)
    it["context"]["installed_apps"] = {amap[a]: {"tools": [tmap[t] for t in v["tools"] if t in tmap]} for a, v in item["context"]["installed_apps"].items()}
    for h in it["history"]:
        if h.get("tool_calls"): h["tool_calls"] = [rename_call(c, amap, tmap, pmap) for c in h["tool_calls"]]
    if "label" in it:
        it["label"]["tool_calls"] = [rename_call(c, amap, tmap, pmap) for c in it["label"]["tool_calls"]]
    return it, cat2
