"""【AI 辅助生成｜Codex · GPT-6】04 双窗判定。调用者必须显式给出经核实的历史和结局。"""

from common import pd, io, package, check, emit

UNKNOWN = "未知"
OUT = "排除"


def classify(day, first=None, *, history=False, through=None, exit_clear=None, dispute=False):
    """first 为已核实首次实施公告日，exit_clear 为已证实此前无警示的正式退市日。"""
    day = pd.Timestamp(day)
    a, b = day + pd.DateOffset(years=1), day + pd.DateOffset(years=2)
    if dispute:
        return (UNKNOWN,) * 3
    if pd.notna(first) and first <= day:
        return (OUT,) * 3
    if pd.notna(exit_clear) and exit_clear <= day:
        return (OUT,) * 3
    if not history:
        return (UNKNOWN,) * 3
    if pd.notna(first) and pd.notna(exit_clear):
        raise ValueError("已证首次事件与无警示退出不可并填")
    if pd.notna(first):
        if first <= a:
            return ("1", "0", OUT)
        if first <= b:
            return ("0", "1", "1")
        return ("0",) * 3

    def no_event(end):
        if (pd.notna(through) and through >= end) or pd.notna(exit_clear):
            return "0"
        return UNKNOWN

    return no_event(a), no_event(b), no_event(b)


def tests():
    table = pd.read_excel(
        io.BytesIO(package()["交接确认表.xlsx"]),
        sheet_name="窗口边界",
        header=2,
        dtype=str,
        keep_default_na=False,
    )
    day = pd.Timestamp("2022-04-30")
    dt = pd.Timestamp
    scenarios = [
        (dict(first=dt(x), history=True))
        for x in [
            "2020-05-10",
            "2022-04-30",
            "2022-05-01",
            "2023-04-30",
            "2023-05-01",
            "2024-04-30",
            "2024-05-01",
        ]
    ]
    scenarios += [
        dict(history=True, through=dt("2024-04-30")),
        dict(history=True),
        dict(history=True, through=dt("2023-04-30")),
        dict(history=False, through=dt("2024-04-30")),
        dict(history=True, exit_clear=dt("2023-01-03")),
    ]
    rows = []

    def run(name, args, goal):
        result = classify(day, **args)
        check(result == goal, "边界 " + name + str((result, goal)))
        rows.append(
            dict(
                scenario=name,
                score="2022-04-30",
                first=str(args.get("first", ""))[:10],
                history=args.get("history", False),
                follow=str(args.get("through", ""))[:10],
                verified_exit=str(args.get("exit_clear", ""))[:10],
                dispute=args.get("dispute", False),
                window1=result[0],
                plan2=result[1],
                team2=result[2],
                passed=True,
            )
        )

    check(len(table) == len(scenarios) == 12, "边界数量")
    for i, args in enumerate(scenarios):
        row = table.iloc[i]
        if i < 7:
            check(row.iloc[1][:10] == str(args["first"])[:10], "事件日变化")
        run(row.iloc[0], args, tuple(row.iloc[2:5]))
    run("仅有摘牌日，历史未核", dict(exit_clear=dt("2022-05-07")), (UNKNOWN,) * 3)
    run(
        "实施年份冲突", dict(dispute=True, history=True, first=dt("2023-01-07")), (UNKNOWN,) * 3
    )
    run("末日随访差一天", dict(through=dt("2024-04-29"), history=True), ("0", UNKNOWN, UNKNOWN))
    run("评分日已退出", dict(exit_clear=day, history=True), (OUT,) * 3)
    run(
        "首窗已核首次，次窗未结束",
        dict(history=True, first=dt("2022-06-30"), through=dt("2022-07-02")),
        ("1", "0", OUT),
    )
    run("仅有候选，历史不可确认", dict(first=dt("2023-07-03"), history=False), (UNKNOWN,) * 3)
    emit(pd.DataFrame(rows), "04_tests")
