import configparser

import frigate_faces as ff


class Cam(object):
    name = "deck"
    blueiris_uri = "http://192.168.254.31:1984/api/frame.jpeg?src=deck"


class HA(object):
    def __init__(self, home=False, broken=False):
        self.home, self.broken = home, broken
        self.asked = []

    def get_presence(self, entity):
        self.asked.append(entity)
        if self.broken:
            raise RuntimeError("unreachable")
        return self.home


class Resp(object):
    def __init__(self, body, ok=True):
        self.body, self.ok = body, ok

    def raise_for_status(self):
        if not self.ok:
            raise ff.requests.HTTPError("500")

    def json(self):
        return self.body


class Frigate(object):
    def __init__(self, events, ok=True):
        self.events, self.ok, self.calls = events, ok, []

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        return Resp(self.events, self.ok)


def cfg(**faces):
    c = configparser.ConfigParser()
    c["frigate"] = {"url": "http://192.168.254.31:5000"}
    c["faces"] = dict({"enabled": "true", "away-entity": "person.someone"}, **faces)
    return c


def event(name, score=0.95, box=(0.4, 0.3, 0.1, 0.4)):
    return {"label": "person", "sub_label": name,
            "data": {"sub_label_score": score, "box": list(box)}}


def person(left=0.41, top=0.31, w=0.1, h=0.4):
    return {"tagName": "person", "probability": 0.85,
            "boundingBox": {"left": left, "top": top, "width": w, "height": h}}


def test_one_person_one_name_is_that_person():
    """2026-11-28: Frigate had a family member named at the garage, and aicam
    still announced them as "person 85% near deck"."""
    p = person(left=0.1)            # boxes need not agree when there is one of each
    names = ff.name_people(Cam(), [p], cfg(), HA(), session=Frigate([event("Alice")]))
    assert names == ["Alice"]
    assert p["face"] == "Alice" and p["face_score"] == 0.95


def test_two_people_are_told_apart_by_where_they_stand():
    a, b = person(left=0.1, top=0.3), person(left=0.6, top=0.3)
    frigate = Frigate([event("Alice", box=(0.6, 0.3, 0.1, 0.4)),
                       event("Bob", box=(0.1, 0.3, 0.1, 0.4))])
    names = ff.name_people(Cam(), [a, b], cfg(), HA(), session=frigate)
    assert a["face"] == "Bob" and b["face"] == "Alice"
    assert names == ["Bob", "Alice"]


def test_an_ambiguous_match_names_nobody():
    # Two people close together and two names recognised on the same spot:
    # nothing says which name is whose.
    a, b = person(left=0.30), person(left=0.32)
    frigate = Frigate([event("Alice", box=(0.31, 0.31, 0.1, 0.4)),
                       event("Bob", box=(0.31, 0.31, 0.1, 0.4))])
    assert ff.name_people(Cam(), [a, b], cfg(), HA(), session=frigate) == []
    assert "face" not in a and "face" not in b


def test_aicams_own_events_and_weak_scores_are_not_names():
    frigate = Frigate([event("aicam"), event("Alice", score=0.6)])
    assert ff.name_people(Cam(), [person()], cfg(), HA(), session=frigate) == []


def test_nothing_is_asked_while_the_away_entity_is_home():
    frigate = Frigate([event("Alice")])
    ha = HA(home=True)
    assert ff.name_people(Cam(), [person()], cfg(), ha, session=frigate) == []
    assert ha.asked == ["person.someone"]
    assert frigate.calls == []


def test_an_unreadable_presence_names_nobody():
    frigate = Frigate([event("Alice")])
    assert ff.name_people(Cam(), [person()], cfg(), HA(broken=True), session=frigate) == []
    assert frigate.calls == []


def test_without_an_away_entity_it_always_runs():
    ha = HA(home=True)
    names = ff.name_people(Cam(), [person()], cfg(**{"away-entity": ""}), ha,
                           session=Frigate([event("Alice")]))
    assert names == ["Alice"] and ha.asked == []


def test_off_unless_enabled():
    c = configparser.ConfigParser()
    c["frigate"] = {"url": "http://x"}
    assert ff.name_people(Cam(), [person()], c, HA(), session=Frigate([event("Alice")])) == []
    assert ff.name_people(Cam(), [person()], cfg(enabled="false"), HA(),
                          session=Frigate([event("Alice")])) == []


def test_a_frigate_error_names_nobody_and_raises_nothing():
    assert ff.name_people(Cam(), [person()], cfg(), HA(), session=Frigate([], ok=False)) == []


def test_the_query_asks_for_recent_people_on_this_camera():
    frigate = Frigate([])
    ff.name_people(Cam(), [person()], cfg(), HA(), session=frigate, now_ts=1000.0)
    q = frigate.calls[0]
    assert q["cameras"] == "deck" and q["labels"] == "person"
    assert q["after"] == 1000.0 - ff.LOOKBACK_SECONDS
