"""Small deterministic JSON-schema subset validator; it never evaluates input."""

import json
from collections.abc import Mapping

from .models import ToolCall, ToolDefinition, ValidatedToolCall


MAX_ARGUMENT_JSON_CHARACTERS = 16_000
MAX_JSON_DEPTH = 12


class ToolArgumentValidationError(ValueError):
    error_code = "invalid_arguments"


class InvalidToolArgumentsJsonError(ToolArgumentValidationError):
    pass


class ToolArgumentsMustBeObjectError(ToolArgumentValidationError):
    pass


class ToolArgumentsSchemaError(ToolArgumentValidationError):
    pass


class ToolArgumentsTooLargeError(ToolArgumentValidationError):
    pass


class ToolArgumentsTooDeepError(ToolArgumentValidationError):
    pass


class ToolArgumentValidator:
    def validate(self, call: ToolCall, definition: ToolDefinition) -> ValidatedToolCall:
        if len(call.arguments_json) > MAX_ARGUMENT_JSON_CHARACTERS:
            raise ToolArgumentsTooLargeError("tool arguments exceeded the fixed size limit")
        try:
            arguments = json.loads(call.arguments_json)
        except (TypeError, json.JSONDecodeError) as error:
            raise InvalidToolArgumentsJsonError("tool arguments are not valid JSON") from error
        if not isinstance(arguments, dict):
            raise ToolArgumentsMustBeObjectError("tool arguments must be a JSON object")
        if _depth(arguments) > MAX_JSON_DEPTH:
            raise ToolArgumentsTooDeepError("tool arguments exceed the nesting limit")
        self._validate_object(arguments, definition.input_schema)
        return ValidatedToolCall(call.tool_call_id, call.tool_name, arguments)

    def _validate_object(self, arguments: Mapping[str, object], schema: Mapping[str, object]) -> None:
        properties = schema.get("properties", {})
        required = schema.get("required", ())
        if not isinstance(properties, Mapping) or not isinstance(required, list):
            raise ToolArgumentsSchemaError("tool schema is invalid")
        if schema.get("additionalProperties") is False:
            unknown = set(arguments).difference(properties)
            if unknown:
                raise ToolArgumentsSchemaError("tool arguments contain an unknown property")
        for name in required:
            if not isinstance(name, str) or name not in arguments:
                raise ToolArgumentsSchemaError("tool arguments are missing a required property")
        for name, value in arguments.items():
            property_schema = properties.get(name)
            if not isinstance(property_schema, Mapping):
                raise ToolArgumentsSchemaError("tool schema property is invalid")
            self._validate_value(value, property_schema)

    @staticmethod
    def _validate_value(value: object, schema: Mapping[str, object]) -> None:
        expected = schema.get("type")
        valid = (
            (expected == "string" and isinstance(value, str))
            or (expected == "number" and type(value) in (int, float))
            or (expected == "integer" and type(value) is int)
            or (expected == "boolean" and type(value) is bool)
        )
        if not valid:
            raise ToolArgumentsSchemaError("tool argument type is invalid")
        if "enum" in schema and value not in schema["enum"]:
            raise ToolArgumentsSchemaError("tool argument is outside its enum")
        if isinstance(value, (int, float)) and type(value) is not bool:
            if "minimum" in schema and value < schema["minimum"]:
                raise ToolArgumentsSchemaError("tool number is below minimum")
            if "maximum" in schema and value > schema["maximum"]:
                raise ToolArgumentsSchemaError("tool number is above maximum")
        if isinstance(value, str):
            if "minLength" in schema and len(value) < schema["minLength"]:
                raise ToolArgumentsSchemaError("tool text is too short")
            if "maxLength" in schema and len(value) > schema["maxLength"]:
                raise ToolArgumentsSchemaError("tool text is too long")


def _depth(value: object) -> int:
    if isinstance(value, dict):
        return 1 + max((_depth(item) for item in value.values()), default=0)
    if isinstance(value, list):
        return 1 + max((_depth(item) for item in value), default=0)
    return 0
