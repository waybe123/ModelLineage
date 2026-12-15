import modellineage as lab


def test_math():
    lab.check()


def test_experiment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert lab.run(**lab.defaults)["rows"] == lab.inspect()["rows"]
