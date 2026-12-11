import datetime as dt

from droneops.preflight import FAIL, PASS, WARN, Mission, check, verdict

TODAY = dt.date(2026, 12, 11)


def m(**kw):
    base = dict(date=TODAY, last_test_or_training=dt.date(2026, 1, 5))
    base.update(kw)
    return Mission(**base)


def rules(findings, status):
    return {f.rule for f in findings if f.status == status}


def test_simple_daytime_flight_is_go():
    f = check(m())
    assert verdict(f) == "GO"


def test_altitude_limit_and_structure_exception():
    assert "107.51(b)" in rules(check(m(max_altitude_ft_agl=450)), FAIL)
    ok = check(m(max_altitude_ft_agl=650, within_400ft_of_structure=True, structure_height_ft=300))
    assert "107.51(b)" in rules(ok, PASS)
    too_high = check(m(max_altitude_ft_agl=750, within_400ft_of_structure=True, structure_height_ft=300))
    assert "107.51(b)" in rules(too_high, FAIL)


def test_night_needs_lights_and_recent_training():
    assert "107.29" in rules(check(m(time_of_day="night")), FAIL)
    assert verdict(check(m(time_of_day="night", anti_collision_light_sm=3))) == "GO"
    old = check(m(time_of_day="night", anti_collision_light_sm=3, last_test_or_training=dt.date(2021, 3, 1),
                  date=dt.date(2022, 12, 1)))
    assert "107.29(a)(1)" in rules(old, FAIL)


def test_recency_24_months():
    assert "107.65" in rules(check(m(last_test_or_training=dt.date(2024, 6, 1))), FAIL)
    assert "107.65" in rules(check(m(last_test_or_training=None)), WARN)


def test_controlled_airspace_needs_authorization():
    assert "107.41" in rules(check(m(airspace="C")), FAIL)
    assert "107.41" in rules(check(m(airspace="C", atc_authorization=True)), PASS)


def test_over_people_categories():
    assert "107.39" in rules(check(m(over_people="non_participants")), FAIL)
    assert "107.110" in rules(check(m(over_people="non_participants", category=1, takeoff_weight_lb=0.5)), FAIL)
    ok = check(m(over_people="non_participants", category=1, takeoff_weight_lb=0.5, exposed_rotating_parts=False))
    assert "107.39" in rules(ok, PASS)
    assert "107.125(b)" in rules(check(m(over_people="crowd", category=3)), FAIL)


def test_remote_id_options():
    assert "89.105" in rules(check(m(remote_id="none")), FAIL)
    assert "89.115(b)" in rules(check(m(remote_id="none", in_fria=True)), PASS)
    assert "89.115(a)" in rules(check(m(remote_id="module", bvlos=True)), FAIL)


def test_waiver_downgrades_waivable_fail_only():
    f = check(m(bvlos=True, waivers=["107.31"]))
    assert "107.31" in rules(f, WARN)
    hz = check(m(hazardous_material=True, waivers=["107.36"]))
    assert "107.36" in rules(hz, FAIL)  # 107.36 is not waivable


def test_weight_and_moving_vehicle():
    assert "107.3" in rules(check(m(takeoff_weight_lb=60)), FAIL)
    assert "107.25(b)" in rules(check(m(from_moving_vehicle="land_or_water")), FAIL)
    assert "107.25(b)" in rules(check(m(from_moving_vehicle="land_or_water", sparsely_populated=True)), PASS)


def test_recreational_is_out_of_scope():
    f = check(m(operation="recreational"))
    assert len(f) == 1 and f[0].status == "INFO"


def test_toml_loading(tmp_path):
    p = tmp_path / "m.toml"
    p.write_text('name = "x"\nmax_altitude_ft_agl = 120\ndate = 2026-12-11\nlast_test_or_training = 2026-01-02\n')
    assert Mission.from_toml(p).max_altitude_ft_agl == 120
    p.write_text('altitude = 5\n')
    import pytest
    with pytest.raises(ValueError):
        Mission.from_toml(p)
