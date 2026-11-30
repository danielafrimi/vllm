# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Register the package's own env flags before any of its modules reads them.
from vllm.models.nemotron_shortcut.nvidia import flags  # noqa: F401

# Fill core's fast top-p registration slots when the model is imported.
from vllm.models.nemotron_shortcut.nvidia import sample  # noqa: F401
