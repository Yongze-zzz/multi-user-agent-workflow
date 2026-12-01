"""
MCP Client – schema loaded from files.
- Load input_schema and output_schema from files.
- No runtime schema generation.
- Optimized argument validation.
"""

# os.environ['TRANSFORMERS_OFFLINE'] = '1'
# os.environ['HF_DATASETS_OFFLINE'] = '1'

import logging
import csv
import asyncio
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from aag.computing_engine.code_executor import DynamicCodeExecutor
from aag.expert_search_engine.database.datatype import GraphData
from aag.utils.stage_tracing import log_stage_event, stage_timer

logger = logging.getLogger(__name__)


async def _await_mcp_with_heartbeat(awaitable, interval_s: float = 0.001):
    """Await an MCP operation while keeping Python 3.13's selector active.

    The experiment host can lose the cross-thread/stdio selector wakeup while
    a large graph process is otherwise idle.  A short timer gives the loop a
    deterministic chance to drain MCP's subprocess pipes.  It does not poll or
    alter the server and adds no extra MCP request.
    """
    task = asyncio.ensure_future(awaitable)
    try:
        while not task.done():
            await asyncio.sleep(interval_s)
        return task.result()
    except BaseException:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        raise


# MCP's stdio transport inherits only a small safe environment allowlist.
# Forward placement/thread controls explicitly so a PyG child observes the
# same resource assignment as the benchmark parent without leaking unrelated
# environment variables into the child.
_MCP_RUNTIME_ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "NVIDIA_VISIBLE_DEVICES",
    "YIGRAPH_PYG_DEVICE",
    "YIGRAPH_PYG_CPU_THREADS",
    "YIGRAPH_PYG_INTEROP_THREADS",
    "YIGRAPH_NATIVE_EXECUTION",
    "YIGRAPH_NATIVE_CPU_THREADS",
    "YIGRAPH_NATIVE_MAX_CONCURRENT_OPS",
    "YIGRAPH_NATIVE_MAX_CONCURRENT_GPU_OPS",
    "YIGRAPH_MCP_CPU_EXECUTOR_WORKERS",
    "YIGRAPH_MCP_GPU_EXECUTOR_WORKERS",
    "YIGRAPH_NATIVE_CACHE_DIR",
    "YIGRAPH_NATIVE_ASSUME_IMMUTABLE_GRAPH",
    "YIGRAPH_NATIVE_CUDA_DEVICE",
    "YIGRAPH_GRAPH_SNAPSHOT_ROOT",
    "YIGRAPH_CUDA_ARCH",
    "CXX",
    "NVCC",
    "OMP_NUM_THREADS",
    "OMP_WAIT_POLICY",
    "OMP_PLACES",
    "OMP_PROC_BIND",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _mcp_runtime_environment() -> Dict[str, str]:
    return {
        key: value
        for key in _MCP_RUNTIME_ENV_KEYS
        if (value := os.environ.get(key)) is not None
    }


class GraphMCPClient:
    """Graph computation MCP client with schema loaded from files."""

    def __init__(self, server_command: str = None, server_args: List[str] = None, schema_dir: Optional[str] = None):
        self.server_command = server_command or sys.executable
        self.server_args = server_args or ["-m", "aag.computing_engine.networkx_server.mcp_server"]
        self.schema_dir = Path(schema_dir) if schema_dir else None
        self.session = None
        self.stdio_client = None
        self._stdio_entered = False
        self._session_entered = False
        self.available_tools = {}
        self.input_schemas_cache = {}
        self.output_schemas_cache = {}
        self.code_executor = DynamicCodeExecutor(
                timeout=120,
                auto_install=True
            )
        
    async def connect(self):
        """Connect to the MCP server."""
        try:
            server_params = StdioServerParameters(
                command=self.server_command,
                args=self.server_args,
                env=_mcp_runtime_environment(),
            )
            
            self.stdio_client = stdio_client(server_params)
            self.read_stream, self.write_stream = await self.stdio_client.__aenter__()
            self._stdio_entered = True
            self.session = ClientSession(self.read_stream, self.write_stream)
        
            
            await self.session.__aenter__()
            self._session_entered = True
            await _await_mcp_with_heartbeat(self.session.initialize())
            await self._load_available_tools()
            
            logger.info("✅ Connected to MCP server")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to connect to MCP server: {e}")
            await self.disconnect()
            return False
    
    async def disconnect(self):
        """Disconnect from the MCP server."""
        try:
            if self._session_entered:
                await self.session.__aexit__(None, None, None)
                self._session_entered = False
            if self._stdio_entered:
                await self.stdio_client.__aexit__(None, None, None)
                self._stdio_entered = False
            logger.info("👋 Disconnected from MCP server")
        except Exception as e:
            logger.error(f"❌ Error while disconnecting: {e}")
    
    def _load_schemas(self, schema_type: str) -> Dict[str, Dict[str, Any]]:
        """
        Load schemas from file (input or output).

        Args:
            schema_type: "input" or "output"

        Returns:
            Map of tool name -> schema.
        """
        if self.schema_dir:
            schema_file = self.schema_dir / f"generated_{schema_type}_schemas.json"
        elif self.server_args:
            if len(self.server_args) >= 2 and self.server_args[0] == "-m":
                module_name = self.server_args[1]
                module_path = module_name.replace('.', '/')
                module_dir = '/'.join(module_path.split('/')[:-1])
                schema_file = Path(__file__).parent.parent.parent / module_dir / f"generated_{schema_type}_schemas.json"
                if module_name == "aag.computing_engine.networkx_server.mcp_server":
                    from aag.utils.path_utils import RUNTIME_ROOT

                    cached = RUNTIME_ROOT / ".cache" / "schemas" / "networkx" / f"generated_{schema_type}_schemas.json"
                    if cached.exists():
                        schema_file = cached
            else:
                schema_file = Path(self.server_args[0]).parent / f"generated_{schema_type}_schemas.json"
        else:
            schema_file = Path(__file__).parent / f"generated_{schema_type}_schemas.json"
        
        if schema_file.exists():
            try:
                with open(schema_file, 'r', encoding='utf-8') as f:
                    schemas = json.load(f)
                logger.info(f"✅ Loaded {schema_type} schemas for {len(schemas)} tools")
                logger.info(f"   File: {schema_file.absolute()}")
                return schemas
            except Exception as e:
                logger.warning(f"⚠️ Failed to load {schema_type} schemas: {e}")
        else:
            logger.warning(f"⚠️ {schema_type} schemas file not found: {schema_file}")
            logger.info("   Hint: run MCP Server first to generate schemas")
        
        return {}
    
    async def _load_available_tools(self):
        """Load and cache available tools (using preloaded schemas)."""
        try:
            tools_response = await _await_mcp_with_heartbeat(
                self.session.list_tools()
            )
            self.input_schemas_cache = self._load_schemas("input")
            self.output_schemas_cache = self._load_schemas("output")
            
            for tool in tools_response.tools:
                tool_name = tool.name
                input_schema = self.input_schemas_cache.get(tool_name)
                output_schema = self.output_schemas_cache.get(tool_name)
                if not input_schema:
                    input_schema = tool.inputSchema
                    logger.debug(f"⚠️ Tool '{tool_name}' using server-provided input_schema")
                
                self.available_tools[tool_name] = {
                    'name': tool_name,
                    'description': tool.description,
                    'input_schema': input_schema,
                    'output_schema': output_schema
                }
            
            logger.info(f"✅ Loaded {len(self.available_tools)} available tools")
        except Exception as e:
            logger.error(f"❌ Failed to load tool list: {e}")
    
    async def list_tools(self) -> List[Dict[str, Any]]:
        """List all available tools."""
        if not self.available_tools:
            await self._load_available_tools()
        return list(self.available_tools.values())
    
    def get_tool_schema(self, tool_name: str, schema_type: str = 'input') -> Optional[Dict[str, Any]]:
        """
        Get schema for a tool.

        Args:
            tool_name: Tool name.
            schema_type: "input" or "output".
        """
        tool = self.available_tools.get(tool_name)
        if not tool:
            logger.warning(f"⚠️ Tool '{tool_name}' not found")
            return None
        
        schema_key = f"{schema_type}_schema"
        schema = tool.get(schema_key)
        
        if not schema:
            logger.debug(f"⚠️ Tool '{tool_name}' has no {schema_type}_schema")
            if schema_type == 'output':
                return self._get_default_output_schema()
        
        return schema
    
    def _get_default_output_schema(self) -> Dict[str, Any]:
        """Return default output schema."""
        return {
            "type": "object",
            "properties": {
                "algorithm": {"type": "string"},
                "success": {"type": "boolean"},
                "result": {"description": "Algorithm result (type varies)"},
                "error": {"type": ["string", "null"]},
                "summary": {"type": ["string", "null"]}
            },
            "required": ["algorithm", "success"]
        }
    
    def validate_arguments(self, tool_name: str, arguments: Dict[str, Any]) -> tuple[bool, Optional[str]]:
        """Validate tool arguments against schema."""
        schema = self.get_tool_schema(tool_name, 'input')

        if not schema:
            return False, f"Tool '{tool_name}' not found or missing input schema"
        
        properties = schema.get('parameters') or schema.get('properties') or {}
        required = schema.get('required', [])

        for req_param in required:
            if req_param not in arguments:
                return False, f"Missing required parameter: {req_param}"
        
        for param_name in arguments.keys():
            if param_name not in properties and param_name != "__post_processing_code__":
                logger.warning(f"⚠️ Parameter '{param_name}' not in schema")
        
        return True, None
    
    async def call_tool(self, tool_name: str, arguments: Dict[str, Any], post_processing_code: Optional[str] = None, global_graph: Optional[GraphData] = None, validate: bool = True) -> Dict[str, Any]: 
        """
        Call MCP tool (supports optional post-processing code)
        
        Args:
            tool_name: Tool name
            arguments: Tool arguments
            post_processing_code: Optional post-processing code
            validate: Whether to validate arguments
        
        Returns:
            Tool execution result dictionary
        """
        try:
            # ========== New: Argument cleaning ==========
            cleaned_arguments = {}
            for key, value in arguments.items():
                # Convert empty containers to None (avoid empty container traps in libraries like NetworkX)
                if isinstance(value, (dict, list)) and len(value) == 0:
                    cleaned_arguments[key] = None
                    logger.warning(f"⚠️ Parameter '{key}' is an empty container, converted to None")
                else:
                    cleaned_arguments[key] = value
            # ========== Argument validation ==========
            if validate:
                is_valid, error_msg = self.validate_arguments(tool_name, arguments)
                if not is_valid:
                    logger.error(f"❌ Argument validation failed: {error_msg}")
                    return {
                        "success": False,
                        "error": f"Argument validation failed: {error_msg}",
                        "summary": "Invalid argument format"
                    }
            
            # ========== Step 1: Call original tool ==========
            logger.info(f"📤 Calling tool {tool_name}...")
            client_call_started_ns = time.time_ns()
            with stage_timer(logger, "mcp.wait", tool=tool_name):
                result = await _await_mcp_with_heartbeat(
                    self.session.call_tool(
                        tool_name,
                        arguments=arguments,
                    )
                )
            client_call_returned_ns = time.time_ns()
            if result.content and len(result.content) > 0:
                content = result.content[0]
                if hasattr(content, 'text'):
                    try:
                        response_text = content.text or ""
                        client_parse_started = time.perf_counter()
                        original_response = json.loads(content.text)
                        client_json_parse_wall_s = (
                            time.perf_counter() - client_parse_started
                        )
                        client_resumed_ns = time.time_ns()
                        original_response["client_json_parse_wall_s"] = round(
                            client_json_parse_wall_s, 6
                        )
                        original_response["mcp_response_bytes"] = len(
                            response_text.encode("utf-8")
                        )
                        original_response["mcp_round_trip_s"] = round(
                            max(0, client_call_returned_ns - client_call_started_ns)
                            / 1e9,
                            6,
                        )
                        # logger.info(f"✅ Tool execution completed: {original_response.get('summary', '')}")
                    except json.JSONDecodeError as e:
                        raw_content = content.text if content.text else "Empty response"
                        logger.error(f"JSON parsing failed: {e} - Raw response: {raw_content}")
                        return {
                            "success": False, 
                            "error": raw_content,
                            "summary": "Server returned non-JSON response"
                        }
                else:
                    return {"success": False, "error": "Tool call failed: Unable to parse tool call result"}
            else:
                return {"success": False, "error": "Tool call failed: Unable to parse tool call result"}

            # Re-emit server-side graph-initialization metrics in the request
            # context.  The outer mcp.wait interval includes transport, server
            # dispatch/queueing, JSON decoding, graph construction, and response
            # encoding; these fields isolate the work performed inside the tool.
            initialization_metrics = {}
            for metric_name in (
                "engine",
                "device",
                "worker_pid",
                "vertex_count",
                "edge_count",
                "graph_decode_wall_s",
                "graph_snapshot_load_wall_s",
                "graph_build_wall_s",
                "graph_info_wall_s",
                "graph_initialize_service_wall_s",
                "server_service_started_ns",
                "server_service_ended_ns",
            ):
                if metric_name in original_response:
                    initialization_metrics[metric_name] = original_response[metric_name]
            if "graph_initialize_service_wall_s" in initialization_metrics:
                server_started_ns = initialization_metrics.get(
                    "server_service_started_ns"
                )
                server_ended_ns = initialization_metrics.get("server_service_ended_ns")
                if isinstance(server_started_ns, int):
                    initialization_metrics["client_to_service_start_s"] = round(
                        max(0, server_started_ns - client_call_started_ns) / 1e9,
                        6,
                    )
                if isinstance(server_ended_ns, int):
                    initialization_metrics["service_to_client_resume_s"] = round(
                        max(0, client_call_returned_ns - server_ended_ns) / 1e9,
                        6,
                    )
                initialization_metrics["mcp_round_trip_s"] = round(
                    max(0, client_call_returned_ns - client_call_started_ns) / 1e9,
                    6,
                )
                log_stage_event(
                    logger,
                    "metric",
                    "graph.initialize_service_metrics",
                    tool=tool_name,
                    algorithm=original_response.get("algorithm"),
                    **initialization_metrics,
                )

            # Re-emit server-side kernel metrics in the request context. MCP
            # servers run in child processes, so this client-side record is the
            # correlation point for request_id/workload/step_id.
            kernel_metrics = {}
            for metric_name in (
                "cpu_kernel_wall_s",
                "cpu_kernel_process_s",
                "device",
                "worker_pid",
                "execution_backend",
                "native_operator",
                "native_threads",
                "native_kernel_wall_s",
                "native_service_wall_s",
                "native_score_finalize_wall_s",
                "native_execution_started_ns",
                "native_execution_ended_ns",
                "native_graph_conversion_wall_s",
                "native_graph_cache_hit",
                "native_build_wall_s",
                "native_admission_wait_s",
                "native_admission_limit",
                "native_admission_resource",
                "mcp_executor_resource",
                "mcp_executor_queue_wait_s",
                "mcp_executor_limit",
                "mcp_executor_worker_thread",
                "native_library",
                "native_iterations",
                "gpu_graph_h2d_ms",
                "gpu_graph_h2d_bytes",
                "gpu_kernel_ms",
                "gpu_result_d2h_ms",
                "gpu_result_d2h_bytes",
                "gpu_result_d2h_reduced",
                "task_wall_s",
                "host_process_s",
                "native_result_mode_requested",
                "native_result_mode_effective",
                "native_result_fallback_reason",
                "native_full_result_items",
                "native_returned_items",
                "native_result_conversion_items",
                "native_result_conversion_wall_s",
                "native_topk_k",
                "native_topk_selection_wall_s",
                "native_topk_location",
                "native_topk_operation_count",
                "native_graph_algorithm_call_count",
                "native_nonfinite_count",
                "result_serialization_items",
                "result_python_serialize_wall_s",
                "response_model_wall_s",
                "server_service_started_ns",
                "server_service_ended_ns",
                "server_pre_encode_wall_s",
                "json_encode_wall_s",
                "json_response_bytes",
                "client_json_parse_wall_s",
                "mcp_response_bytes",
                "mcp_round_trip_s",
            ):
                if metric_name in original_response:
                    kernel_metrics[metric_name] = original_response[metric_name]
            server_started_ns = original_response.get("server_service_started_ns")
            server_ended_ns = original_response.get("server_service_ended_ns")
            if isinstance(server_started_ns, int):
                client_to_service_start_s = max(
                    0, server_started_ns - client_call_started_ns
                ) / 1e9
                kernel_metrics["client_to_service_start_s"] = round(
                    client_to_service_start_s, 6
                )
                queue_wait_s = float(
                    original_response.get("mcp_executor_queue_wait_s") or 0.0
                )
                kernel_metrics["rpc_outbound_dispatch_residual_s"] = round(
                    max(0.0, client_to_service_start_s - queue_wait_s), 6
                )
            if isinstance(server_ended_ns, int):
                service_to_client_return_s = max(
                    0, client_call_returned_ns - server_ended_ns
                ) / 1e9
                kernel_metrics["service_to_client_return_s"] = round(
                    service_to_client_return_s, 6
                )
                encode_s = float(original_response.get("json_encode_wall_s") or 0.0)
                kernel_metrics["rpc_inbound_protocol_residual_s"] = round(
                    max(0.0, service_to_client_return_s - encode_s), 6
                )
            result_payload = original_response.get("result")
            if isinstance(result_payload, dict):
                for metric_name in (
                    "device",
                    "gpu_kernel_ms",
                    "task_wall_s",
                    "peak_memory_bytes",
                    "peak_memory_scope",
                    "gpu_timing_scope",
                    "worker_pid",
                    "cuda_visible_devices",
                    "cuda_logical_index",
                    "cuda_device_name",
                    "cuda_device_uuid",
                    "cuda_physical_selector",
                    "execution_backend",
                    "torch_intraop_threads",
                    "torch_interop_threads",
                ):
                    if metric_name in result_payload:
                        kernel_metrics[metric_name] = result_payload[metric_name]
            has_kernel_timing = any(
                metric_name in kernel_metrics
                for metric_name in (
                    "cpu_kernel_wall_s",
                    "cpu_kernel_process_s",
                    "gpu_kernel_ms",
                    "task_wall_s",
                )
            )
            if has_kernel_timing:
                log_stage_event(
                    logger,
                    "metric",
                    "compute.kernel_metrics",
                    tool=tool_name,
                    algorithm=original_response.get("algorithm"),
                    **kernel_metrics,
                )

            # ========== Step 2: If post-processing code exists, call post-processing tool ==========
            if post_processing_code:
                logger.info(f"📤 Applying post-processing code...")
                try:
                    # ✅ Key change: Use local executor for processing
                    processed_data = self.code_executor.execute(
                        post_processing_code, 
                        original_response.get("result"),  # Only pass the result part
                        global_graph=global_graph
                    )
                    
                    # Update return result
                    original_response["result"] = processed_data
                    original_response["summary"] = original_response.get("summary", "") + " (Local post-processing applied)"
                    
                    logger.info(f"✅ Post-processing execution completed")
                    # logger.info(f"Key results extracted: {processed_data}")
                    processed_result = original_response.get("result")
                    logger.info(
                        "post_processing_status: algorithm=%s success=%s result_type=%s result_size=%s",
                        original_response.get("algorithm"),
                        original_response.get("success"),
                        type(processed_result).__name__,
                        len(processed_result) if hasattr(processed_result, "__len__") else "n/a",
                    )
                    return original_response
                    
                except Exception as post_error:
                    logger.error(f"Post-processing execution failed: {post_error}")
                    # logger.warning("⚠️ Post-processing failed, returning original result")
                    # return original_response
                    return {"success": False, "error": f"❌ Post-processing code execution failed:  {post_error}"}
            
            return original_response
        
        except Exception as e:
            logger.error(f"❌ Tool call failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "summary": "Tool call error"
            }
            
    def print_tool_info(self, tool_name: str):
        """Print detailed tool info."""
        tool = self.available_tools.get(tool_name)
        if not tool:
            print(f"❌ Tool '{tool_name}' not found")
            return
        
        print(f"\n{'='*60}")
        print(f"Tool: {tool['name']}")
        print(f"Description: {tool['description']}")
        
        print(f"\n--- Input Schema ---")
        input_schema = tool.get('input_schema')
        if input_schema:
            print(json.dumps(input_schema, indent=2, ensure_ascii=False))
        else:
            print("⚠️ No Input Schema")
        
        print(f"\n--- Output Schema ---")
        output_schema = tool.get('output_schema')
        if output_schema:
            print(json.dumps(output_schema, indent=2, ensure_ascii=False))
        else:
            print("⚠️ No Output Schema")
            
        print(f"{'='*60}\n")
    

    def load_data_from_csv(self, accounts_file: str, transactions_file: str) -> tuple:
        """Load graph data from CSV files (with type handling)."""
        vertices = []
        edges = []
        
        try:
            logger.info(f"📖 Reading accounts: {accounts_file}")
            with open(accounts_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    vertex = {
                        'vid': row['acct_id'],
                        'properties': {k: v for k, v in row.items() if k != 'acct_id'}
                    }
                    vertices.append(vertex)
            
            logger.info(f"📖 Reading transactions: {transactions_file}")
            with open(transactions_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    properties = {}
                    for k, v in row.items():
                        if k not in ['orig_acct', 'bene_acct']:
                            try:
                                if '.' in v:
                                    properties[k] = float(v)
                                else:
                                    properties[k] = int(v)
                            except (ValueError, TypeError):
                                properties[k] = v
                    
                    edge = {
                        'src': row['orig_acct'],
                        'dst': row['bene_acct'],
                        'rank': 0,
                        'properties': properties
                    }
                    edges.append(edge)
            
            logger.info(f"✅ Loaded {len(vertices)} vertices and {len(edges)} edges")
            return vertices, edges
            
        except Exception as e:
            logger.error(f"❌ CSV data load failed: {e}")
            raise


async def create_client_and_connect() -> GraphMCPClient:
    """Create and connect the client."""
    client = GraphMCPClient()
    success = await client.connect()
    if not success:
        raise ConnectionError("Failed to connect to MCP server")
    return client


if __name__ == "__main__":
    print("GraphMCPClient – schema file version")
