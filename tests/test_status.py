import json

import pytest
from pydantic import BaseModel

from app.agents.action_agent import ANY_FIELDS, FIELDS
from app.forms.validators import status


@pytest.mark.parametrize(("raw", "value"), [("true", "1"), ("True", "1"), ("false", "0"), ("band", "0")])
def test_status_accepts_the_words_and_booleans_a_model_sends(raw: str, value: str) -> None:
    result = status(raw)
    assert (result.ok, result.value) == (True, value)


@pytest.mark.parametrize("model", [*FIELDS.values(), ANY_FIELDS])
def test_the_model_is_told_the_only_two_status_values(model: type[BaseModel]) -> None:
    assert '"enum": ["Active", "Inactive"]' in json.dumps(model.model_json_schema())
