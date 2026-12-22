"""A file two targets load registers each unit under the digest each target asks with.

Every call of the corpus is lowered for the device and the host (each lead order), merged, and
the host half is built and linked. For every unit and every target its description names, the
digest that target's door is asked with (its plan's, else the unit's own) must be held by the
file, and every unit the host lists must load through the door by the host's digest. The device
half is lowered and merged but never built, so no device compiler is needed.
"""

import json
import os
import sys
import tempfile

import test_end_to_end as e2

import _aerie as o


def host_digest(unit):
    """The digest the host target states for a merged unit: its plan's, else the unit's own."""
    own = unit["meta"]["digest"]
    for record in unit["meta"]["targets"]:
        if record["key"] == "host":
            return (record.get("plan") or {}).get("digest") or own
    return own


def host_stages(unit):
    """The stage units the host library names for a merged unit: its plan's, else its own."""
    for record in unit["meta"]["targets"]:
        if record["key"] == "host" and (record.get("plan") or {}).get("stages") is not None:
            return record["plan"]["stages"]
    return unit["meta"]["stages"]


def run(done, dist):
    """Check every corpus call in both lead orders; returns the number of units loaded."""
    c = o.Ctx()
    libs, folders, machines = {}, {}, {}
    for key, folder_name in (("host", "aerie_cpu"), ("cuda", "aerie_cuda")):
        folders[key] = os.path.join(dist, folder_name)
        _, path = e2.library_of(folders[key])
        libs[key] = c.backend_open(os.path.dirname(path))
        ask = {"target": key, "options": {}, "opt_level": "", "root": tempfile.mkdtemp()}
        machines[key] = json.loads(c.backend_machine(libs[key], json.dumps(ask)))
    roster = c.backend_roster(json.dumps([folders["host"], folders["cuda"]]))
    door = o.Door(libs["host"])
    ext = "dylib" if sys.platform == "darwin" else "so"
    loaded, differing, refused, unloaded, asks, crossed = 0, 0, 0, 0, 0, 0
    with open(e2.CORPUS) as lines:
        calls = [json.loads(line) for line in lines]
    for call in calls:
        for order in (["cuda", "host"], ["host", "cuda"]):
            answers = {}
            try:
                for at, target in enumerate(order):
                    request = {**call["request"], "target": target, "machine": machines[target]}
                    if at:
                        request["peer"] = {order[0]: answers[order[0]]["peer"]}
                    text = c.backend_lower(
                        libs[target], call["dump"], call["dialects"], json.dumps(request)
                    )
                    answers[target] = json.loads(text)
                plan = json.loads(c.backend_plan(roster, json.dumps(order)))
                asked = json.dumps({"plan": plan, "answers": [answers[k] for k in order]})
                merged = json.loads(c.backend_merge(libs[order[0]], asked))
            except ValueError:
                refused += (
                    1  # a library that refuses the kernel for its target has no unit to register
                )
                continue
            root = tempfile.mkdtemp(prefix="aerie_link_digests_")
            builds = [
                json.loads(c.backend_build(libs["host"], json.dumps(b["ask"]), root))
                for b in merged["builds"]
                if b["ask"]["key"] == "host"
            ]
            library = f"lib{call['name']}_{'_'.join(order)}.{ext}"
            linked = json.loads(
                c.backend_link(
                    libs["host"], json.dumps(builds), json.dumps([merged]), library, root
                )
            )
            with open(linked["library"], "rb") as built:
                raw = built.read()
            # every target the description names asks its door with a digest the file holds
            for unit in merged["units"]:
                described = unit["description"]
                for target, record in described["targets"].items():
                    ask = (record.get("plan") or {}).get("digest") or described["digest"]
                    where = f"{call['name']} {'/'.join(order)} {unit['meta']['name']} {target}"
                    assert bytes.fromhex(ask) in raw, f"{where}: the file holds no {ask[:12]}"
                    asks += 1
            # the host door asked for another target's entry is refused by name
            for unit in merged["units"]:
                top = unit["meta"]["digest"]
                if host_digest(unit) == top or not any(
                    r["key"] == "host" for r in unit["meta"]["targets"]
                ):
                    continue
                try:
                    door.unit_load(linked["library"], unit["meta"]["name"], bytes.fromhex(top))
                except o.BadRequest as why:
                    assert unit["meta"]["name"] in str(why), str(why)
                    crossed += 1
            # a unit only the device lists is not in the host library; a split unit's stages and
            # a dispatch group's branches are listed whether or not they write a text of their
            # own, and they load first, as the unit that names them takes them in deps
            pending = [
                u
                for u in merged["units"]
                if any(r["key"] == "host" for r in u["meta"]["targets"]) or host_stages(u)
            ]
            handles = {}
            while pending:
                waiting = []
                for unit in pending:
                    name = unit["meta"]["name"]
                    want, top = host_digest(unit), unit["meta"]["digest"]
                    where = f"{call['name']} {'/'.join(order)} {name}"
                    assert bytes.fromhex(want) in raw, f"{where}: the library holds no {want[:12]}"
                    try:
                        handles[name] = door.unit_load(
                            linked["library"],
                            name,
                            bytes.fromhex(want),
                            deps=list(handles.values()),
                        )
                    except o.BadRequest as why:
                        last = str(why)
                        assert "not in deps" in last, f"{where}: {last}"
                        waiting.append(unit)
                        continue
                    if want != top:
                        differing += 1
                    loaded += 1
                # units whose dependencies the door plans in an order of its own (a dispatch
                # group's branches name each other) are checked by the digest bytes above
                assert all("not in deps" in last for _ in waiting), last
                if len(waiting) == len(pending):
                    unloaded += len(waiting)
                    break
                pending = waiting
    assert differing, "no corpus unit differs between the targets: the row proves nothing"
    assert loaded > refused, (loaded, refused)
    assert crossed, "no host door refused the entry of the other target's plan"
    done.append(
        f"link digests: {loaded} units load by their host plan's digest ({differing} differ from "
        f"the top), {asks} asks of every target found in the file, {crossed} entries of "
        f"the other plan refused by name, {unloaded} only group branches are checked "
        f"by bytes, {refused} calls refused"
    )
    return loaded


if __name__ == "__main__":
    print(f"test_link_digests: {run([], os.environ['AERIE_DIST'])} units loaded")
