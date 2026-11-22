"""Fixture checks for the Juno 3 release gate."""
from projects.juno3.common import meets


def test_floors():
    assert meets(1.0, ">=", 1.0)
    assert meets(0.375, ">=", 0.375)
    assert not meets(0.041, ">=", 0.10)
    assert meets(0.163, ">=", 0.10)
    assert not meets(0.0, ">=", 0.10)
    assert meets(0.0, "<=", 0.0)
    assert not meets(0.1, "<=", 0.0)
    return True


if __name__ == "__main__":
    ok = test_floors()
    print(f"unit floors  ok {int(ok)}")
