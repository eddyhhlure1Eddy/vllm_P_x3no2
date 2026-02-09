"""
MiniMax-M2.1 vLLM Deployment Control Panel
Author: eddy
Description: TTK-based GUI for managing MiniMax-M2.1-NVFP4 deployment
             on remote 3x RTX PRO 6000 Blackwell GPUs via WinRM + WSL2
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import subprocess
import threading
import json
import math
import os
import time
import tempfile
import urllib.request
import urllib.error
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("MiniMaxPanel")


class MiniMaxPanel:
    """Main control panel for MiniMax-M2.1 vLLM deployment."""

    # ── Successful 3-GPU PP=3 EP deployment parameters ──
    DEFAULT_CONFIG = {
        "remote_ip": "192.168.31.123",
        "wsl_distro": "Ubuntu-vLLM",
        "model_path": "/models/Minimax2.1nvfp4/",
        "venv_path": "/opt/vllm/venv/bin/activate",
        "cuda_home": "/usr/local/cuda-13.0",
        "script_name": "launch_minimax_3gpu.sh",
        "script_remote_path": "/opt/launch_minimax_3gpu.sh",
        "task_name": "ServeMiniMax",
        # vLLM serve parameters (successful 3-GPU config)
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 3,
        "enable_expert_parallel": True,
        "trust_remote_code": True,
        "dtype": "auto",
        "kv_cache_dtype": "fp8",
        "host": "0.0.0.0",
        "port": 8000,
        "gpu_memory_utilization": 0.90,
        "max_model_len": "auto",
        "max_num_seqs": 1,
        "max_num_batched_tokens": 4096,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": True,
        "enable_auto_tool_choice": True,
        "tool_call_parser": "minimax_m2",
        "reasoning_parser": "",
        # Generation config override (server-side defaults)
        "gen_max_tokens": "",
        "gen_temperature": "",
        "gen_top_p": "",
        "gen_top_k": "",
        # CUDA Graph / Compilation
        "enforce_eager": False,
        "cudagraph_capture_sizes": "",
        "max_cudagraph_capture_size": "",
        # Memory / CPU offload
        "cpu_offload_gb": 0,
        "swap_space": 4,
        "kv_cache_memory_bytes": "24",
        "calculate_kv_scales": False,
        # Environment variables
        "vllm_use_v1": True,
        "vllm_use_flashinfer_moe_fp4": True,
        "omp_num_threads": 8,
        "cuda_visible_devices": "0,1,2",
        # NCCL settings for Blackwell WSL2
        "nccl_debug": "INFO",
        "nccl_ib_disable": 1,
        "nccl_p2p_disable": 0,
        "nccl_shm_disable": 0,
        "nccl_nvls_enable": 0,
        "nccl_cumem_enable": 0,
        "nccl_net_gdr_level": 0,
        "nccl_socket_ifname": "eth0",
    }

    # Config file: saved alongside the panel .py file
    CONFIG_FILE = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "minimax_panel_config.json",
    )
    # Directory where panel lives (for script output etc.)
    PANEL_DIR = os.path.dirname(os.path.abspath(__file__))

    # ── Dropdown / Combobox options for parameter fields ──
    DROPDOWN_OPTIONS = {
        "model_path": ["/models/Minimax2.1nvfp4/", "/models/glm4.7_nvfp4/"],
        "dtype": ["auto", "bfloat16", "float16", "float32"],
        "kv_cache_dtype": ["auto", "fp8", "fp8_e4m3", "fp8_e5m2"],
        "tensor_parallel_size": ["1", "2", "3", "4"],
        "pipeline_parallel_size": ["1", "2", "3", "4"],
        "gpu_memory_utilization": [
            "0.50", "0.55", "0.60", "0.65", "0.70",
            "0.75", "0.80", "0.85", "0.90", "0.95",
        ],
        "max_model_len": ["auto", "196608", "163840", "131072", "65536", "32768", "16384", "8192"],
        "max_num_seqs": ["1", "2", "4", "8", "16", "32", "64", "128", "256"],
        "max_num_batched_tokens": ["1024", "2048", "4096", "8192", "16384", "32768"],
        "host": ["0.0.0.0", "127.0.0.1", "localhost"],
        "port": ["8000", "8001", "8080", "5000"],
        "tool_call_parser": [
            "minimax_m2", "glm47", "glm45", "hermes", "mistral",
            "llama3_json", "llama4_json", "deepseek_v3", "deepseek_v31",
            "internlm", "jamba", "pythonic", "granite", "qwen",
            "qwen3_xml", "kimi_k2", "hunyuan_a13b", "xlam",
        ],
        "reasoning_parser": [
            "", "minimax_m2_append_think", "minimax_m2",
            "glm45", "deepseek_r1", "deepseek_v3",
            "granite", "qwen3", "kimi_k2", "hunyuan_a13b", "mistral",
        ],
        "gen_max_tokens": [
            "", "1024", "2048", "4096", "8192", "16000",
            "32000", "65536", "131072",
        ],
        "gen_temperature": [
            "", "0.0", "0.1", "0.3", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0", "1.5",
        ],
        "gen_top_p": [
            "", "0.1", "0.3", "0.5", "0.7", "0.8", "0.9", "0.95", "1.0",
        ],
        "gen_top_k": [
            "", "-1", "1", "5", "10", "20", "40", "50", "100",
        ],
        "swap_space": ["0", "1", "2", "4", "8", "16"],
        "cpu_offload_gb": ["0", "1", "2", "4", "8", "16", "32"],
        "kv_cache_memory_bytes": [
            "", "8", "10", "12", "16", "20", "24", "28", "32", "40", "48",
        ],
        "omp_num_threads": ["1", "2", "4", "8", "16"],
        "nccl_debug": ["INFO", "WARN", "ERROR", "TRACE"],
        "cuda_visible_devices": ["0,1,2,3", "0,1,2", "0,1", "0"],
    }

    # model_type -> recommended parser presets (auto-applied on model switch)
    MODEL_PARSER_PRESETS = {
        "minimax_moe": {
            "tool_call_parser": "minimax_m2",
            "reasoning_parser": "minimax_m2_append_think",
        },
        "glm4_moe": {
            "tool_call_parser": "glm47",
            "reasoning_parser": "glm45",
        },
        "glm4": {
            "tool_call_parser": "glm45",
            "reasoning_parser": "glm45",
        },
        "deepseek_v3": {
            "tool_call_parser": "deepseek_v3",
            "reasoning_parser": "deepseek_r1",
        },
        "qwen3_moe": {
            "tool_call_parser": "qwen3_xml",
            "reasoning_parser": "qwen3",
        },
        "qwen3": {
            "tool_call_parser": "qwen",
            "reasoning_parser": "qwen3",
        },
    }

    # Fields shown in model info panel (key in model config.json -> display label)
    MODEL_INFO_FIELDS = [
        ("architectures", "\u6a21\u578b\u67b6\u6784"),
        ("model_type", "\u6a21\u578b\u7c7b\u578b"),
        ("max_position_embeddings", "\u6700\u5927\u4f4d\u7f6e\u7f16\u7801"),
        ("num_hidden_layers", "\u9690\u85cf\u5c42\u6570"),
        ("hidden_size", "\u9690\u85cf\u7ef4\u5ea6"),
        ("num_local_experts", "\u672c\u5730\u4e13\u5bb6\u6570"),
        ("num_experts_per_tok", "\u6bcf Token \u4e13\u5bb6\u6570"),
        ("torch_dtype", "\u6a21\u578b\u7cbe\u5ea6"),
        ("vocab_size", "\u8bcd\u8868\u5927\u5c0f"),
        ("num_attention_heads", "\u6ce8\u610f\u529b\u5934\u6570"),
        ("num_key_value_heads", "KV \u5934\u6570"),
    ]

    def __init__(self, root):
        self.root = root
        self.root.title("MiniMax-M2.1 vLLM \u63a7\u5236\u9762\u677f")
        self.root.geometry("1100x850")
        self.root.minsize(1000, 750)

        self.config = dict(self.DEFAULT_CONFIG)
        self._load_config()
        self.model_config = {}
        self._combo_widgets = {}
        self._model_info_labels = {}
        self.monitoring = False
        self.monitor_thread = None
        self._deploying = False
        self._save_debounce_id = None

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Success.TLabel", foreground="green")
        style.configure("Error.TLabel", foreground="red")
        style.configure("Warning.TLabel", foreground="orange")
        style.configure("Header.TLabel", font=("Segoe UI", 10, "bold"))
        style.configure("Status.TLabel", font=("Segoe UI", 11, "bold"))
        style.configure("Big.TButton", padding=(12, 6))
        style.configure("Deploy.TButton", padding=(16, 8))

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ──────────────────────────────────────────────────────────
    #  UI Construction
    # ──────────────────────────────────────────────────────────

    def _build_ui(self):
        """Build the main UI layout with 4 tabs and status bar."""
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        tab_deploy = ttk.Frame(notebook)
        notebook.add(tab_deploy, text="  \u90e8\u7f72\u4e0e\u76d1\u63a7  ")
        self._build_deploy_tab(tab_deploy)

        tab_params = ttk.Frame(notebook)
        notebook.add(tab_params, text="  \u53c2\u6570\u914d\u7f6e  ")
        self._build_params_tab(tab_params)

        tab_api = ttk.Frame(notebook)
        notebook.add(tab_api, text="  API \u6d4b\u8bd5  ")
        self._build_api_tab(tab_api)

        tab_logs = ttk.Frame(notebook)
        notebook.add(tab_logs, text="  \u8fd0\u884c\u65e5\u5fd7  ")
        self._build_logs_tab(tab_logs)

        # Status bar
        status_frame = ttk.Frame(self.root)
        status_frame.pack(fill=tk.X, padx=8, pady=(0, 8))
        self.status_label = ttk.Label(status_frame, text="\u5c31\u7eea", style="Status.TLabel")
        self.status_label.pack(side=tk.LEFT)
        self.progress = ttk.Progressbar(status_frame, mode="indeterminate", length=200)
        self.progress.pack(side=tk.RIGHT, padx=(8, 0))

    # ── Tab 1: Deploy & Monitor ──

    def _build_deploy_tab(self, parent):
        """Build deployment and monitoring controls."""
        top = ttk.Frame(parent)
        top.pack(fill=tk.X, padx=8, pady=8)

        # Connection info
        conn_frame = ttk.LabelFrame(top, text="\u8fde\u63a5\u4fe1\u606f", padding=8)
        conn_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(conn_frame, text="\u8fdc\u7a0b IP:").grid(row=0, column=0, sticky=tk.W, padx=4)
        self._var_ip = tk.StringVar(value=self.config["remote_ip"])
        self._var_ip.trace_add("write", lambda *_: self._on_param_auto_apply())
        self.entry_ip = ttk.Entry(conn_frame, textvariable=self._var_ip, width=20)
        self.entry_ip.grid(row=0, column=1, sticky=tk.W, padx=4)

        ttk.Label(conn_frame, text="WSL \u53d1\u884c\u7248:").grid(row=0, column=2, sticky=tk.W, padx=4)
        self._var_distro = tk.StringVar(value=self.config["wsl_distro"])
        self._var_distro.trace_add("write", lambda *_: self._on_param_auto_apply())
        self.entry_distro = ttk.Entry(conn_frame, textvariable=self._var_distro, width=20)
        self.entry_distro.grid(row=0, column=3, sticky=tk.W, padx=4)

        ttk.Label(conn_frame, text="\u7aef\u53e3:").grid(row=0, column=4, sticky=tk.W, padx=4)
        self._var_port = tk.StringVar(value=str(self.config["port"]))
        self._var_port.trace_add("write", lambda *_: self._on_param_auto_apply())
        self.entry_port = ttk.Entry(conn_frame, textvariable=self._var_port, width=8)
        self.entry_port.grid(row=0, column=5, sticky=tk.W, padx=4)

        # Calculate GPU count from TP * PP
        gpu_count = int(self.config["tensor_parallel_size"]) * int(self.config["pipeline_parallel_size"])

        # Action buttons - row 1: primary actions
        btn_frame = ttk.LabelFrame(top, text="\u64cd\u4f5c", padding=8)
        btn_frame.pack(fill=tk.X, pady=(0, 8))

        self.btn_deploy = ttk.Button(
            btn_frame, text=f"\u4e00\u952e\u90e8\u7f72 {gpu_count}-GPU (\u751f\u6210+\u4e0a\u4f20+\u542f\u52a8)",
            style="Deploy.TButton", command=self._on_deploy,
        )
        self.btn_deploy.grid(row=0, column=0, columnspan=2, padx=4, pady=4, sticky=tk.W)

        self.btn_stop = ttk.Button(btn_frame, text="\u505c\u6b62\u670d\u52a1", style="Big.TButton", command=self._on_stop)
        self.btn_stop.grid(row=0, column=2, padx=4, pady=4)

        self.btn_check = ttk.Button(btn_frame, text="\u68c0\u67e5\u72b6\u6001", style="Big.TButton", command=self._on_check_status)
        self.btn_check.grid(row=1, column=0, padx=4, pady=4)

        self.btn_gpu = ttk.Button(btn_frame, text="GPU \u663e\u5b58", style="Big.TButton", command=lambda: self._on_gpu_check(silent=False))
        self.btn_gpu.grid(row=1, column=1, padx=4, pady=4)

        self.btn_monitor = ttk.Button(btn_frame, text="\u5f00\u59cb\u76d1\u63a7", style="Big.TButton", command=self._on_toggle_monitor)
        self.btn_monitor.grid(row=1, column=2, padx=4, pady=4)

        self.btn_generate = ttk.Button(btn_frame, text="\u4ec5\u751f\u6210\u811a\u672c", style="Big.TButton", command=self._on_generate_script)
        self.btn_generate.grid(row=1, column=3, padx=4, pady=4)

        # GPU Status display
        gpu_frame = ttk.LabelFrame(
            parent,
            text=f"GPU \u72b6\u6001 ({gpu_count}x RTX PRO 6000 Blackwell 96GB)",
            padding=8,
        )
        gpu_frame.pack(fill=tk.X, padx=8, pady=(0, 8))

        self.gpu_labels = []
        for i in range(gpu_count):
            frame = ttk.Frame(gpu_frame)
            frame.pack(fill=tk.X, pady=2)
            lbl_name = ttk.Label(frame, text=f"GPU {i}:", style="Header.TLabel", width=8)
            lbl_name.pack(side=tk.LEFT)
            pb = ttk.Progressbar(frame, length=400, mode="determinate", maximum=100)
            pb.pack(side=tk.LEFT, padx=(4, 8))
            lbl_info = ttk.Label(frame, text="-- MiB / -- MiB (--.--%)", width=35)
            lbl_info.pack(side=tk.LEFT)
            self.gpu_labels.append({"bar": pb, "label": lbl_info})

        self.gpu_timestamp = ttk.Label(gpu_frame, text="", foreground="gray")
        self.gpu_timestamp.pack(anchor=tk.E, padx=4)

        # Output console
        console_frame = ttk.LabelFrame(parent, text="\u63a7\u5236\u53f0\u8f93\u51fa", padding=4)
        console_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        console_btn_row = ttk.Frame(console_frame)
        console_btn_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(console_btn_row, text="\u6e05\u7a7a\u63a7\u5236\u53f0", command=self._on_clear_console).pack(side=tk.RIGHT, padx=4)

        self.console = scrolledtext.ScrolledText(
            console_frame, height=10, font=("Consolas", 9),
            bg="#1e1e1e", fg="#d4d4d4", insertbackground="white",
        )
        self.console.pack(fill=tk.BOTH, expand=True)

    # ── Tab 2: Parameters ──

    def _build_params_tab(self, parent):
        """Build parameters configuration tab with scrollable sections."""
        canvas = tk.Canvas(parent)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scroll_frame = ttk.Frame(canvas)

        scroll_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas_window = canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        # Make scroll_frame expand to canvas width
        def _on_canvas_configure(event):
            canvas.itemconfig(canvas_window, width=event.width)
        canvas.bind("<Configure>", _on_canvas_configure)

        # Enable mouse wheel scrolling
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8, pady=8)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=8)

        self.param_vars = {}

        # ---- Model Info (auto-read from config.json) ----
        model_info_frame = ttk.LabelFrame(
            scroll_frame,
            text="\u6a21\u578b\u4fe1\u606f (\u4ece config.json \u81ea\u52a8\u8bfb\u53d6)",
            padding=8,
        )
        model_info_frame.pack(fill=tk.X, pady=(0, 8), padx=4)

        mi_btn_row = ttk.Frame(model_info_frame)
        mi_btn_row.pack(fill=tk.X, pady=(0, 6))
        self.btn_scan_models = ttk.Button(
            mi_btn_row,
            text="\u626b\u63cf\u8fdc\u7aef\u6a21\u578b",
            style="Big.TButton",
            command=self._on_scan_models,
        )
        self.btn_scan_models.pack(side=tk.LEFT, padx=4)
        self.btn_read_model = ttk.Button(
            mi_btn_row,
            text="\u8bfb\u53d6\u6a21\u578b\u914d\u7f6e (config.json)",
            style="Big.TButton",
            command=self._on_read_model_config,
        )
        self.btn_read_model.pack(side=tk.LEFT, padx=4)
        self.model_status_label = ttk.Label(
            mi_btn_row, text="\u672a\u8bfb\u53d6", foreground="gray",
        )
        self.model_status_label.pack(side=tk.LEFT, padx=8)

        mi_grid = ttk.Frame(model_info_frame)
        mi_grid.pack(fill=tk.X)
        for row_idx, (cfg_key, display_label) in enumerate(self.MODEL_INFO_FIELDS):
            col = (row_idx % 2) * 2
            row = row_idx // 2
            ttk.Label(mi_grid, text=f"{display_label}:").grid(
                row=row, column=col, sticky=tk.W, padx=4, pady=1,
            )
            lbl = ttk.Label(mi_grid, text="--", foreground="blue", width=26)
            lbl.grid(row=row, column=col + 1, sticky=tk.W, padx=4, pady=1)
            self._model_info_labels[cfg_key] = lbl

        # ---- vLLM Serve Parameters ----
        vllm_frame = ttk.LabelFrame(scroll_frame, text="vLLM \u670d\u52a1\u53c2\u6570", padding=8)
        vllm_frame.pack(fill=tk.X, pady=(0, 8), padx=4)

        vllm_params = [
            ("model_path", "\u6a21\u578b\u8def\u5f84", "str"),
            ("tensor_parallel_size", "\u5f20\u91cf\u5e76\u884c (TP)", "int"),
            ("pipeline_parallel_size", "\u6d41\u6c34\u7ebf\u5e76\u884c (PP)", "int"),
            ("enable_expert_parallel", "\u4e13\u5bb6\u5e76\u884c (EP)", "bool"),
            ("dtype", "\u6570\u636e\u7c7b\u578b", "str"),
            ("kv_cache_dtype", "KV \u7f13\u5b58\u7c7b\u578b", "str"),
            ("host", "\u76d1\u542c\u5730\u5740", "str"),
            ("port", "\u76d1\u542c\u7aef\u53e3", "int"),
            ("gpu_memory_utilization", "GPU \u663e\u5b58\u5229\u7528\u7387", "float"),
            ("max_model_len", "\u6700\u5927\u4e0a\u4e0b\u6587\u957f\u5ea6 (auto=\u81ea\u52a8)", "str"),
            ("max_num_seqs", "\u6700\u5927\u5e76\u53d1\u6570", "int"),
            ("max_num_batched_tokens", "\u6bcf\u6b65\u6700\u5927\u6279\u5904\u7406 Token", "int"),
            ("enable_chunked_prefill", "\u5206\u5757\u9884\u586b\u5145", "bool"),
            ("enable_prefix_caching", "\u524d\u7f00\u7f13\u5b58", "bool"),
            ("trust_remote_code", "\u4fe1\u4efb\u8fdc\u7a0b\u4ee3\u7801", "bool"),
            ("enable_auto_tool_choice", "\u81ea\u52a8\u5de5\u5177\u9009\u62e9", "bool"),
            ("tool_call_parser", "\u5de5\u5177\u8c03\u7528\u89e3\u6790\u5668", "str"),
            ("reasoning_parser", "Reasoning Parser (think)", "str"),
        ]
        self._build_param_section(vllm_frame, vllm_params)

        # Bind model_path combobox: auto-read config.json on selection change
        if "model_path" in self._combo_widgets:
            self._combo_widgets["model_path"].bind(
                "<<ComboboxSelected>>",
                lambda _e: self.root.after(100, self._on_read_model_config),
            )

        # ---- Generation Config Override (server-side defaults) ----
        gen_frame = ttk.LabelFrame(
            scroll_frame,
            text="Generation Config Override (--override-generation-config)",
            padding=8,
        )
        gen_frame.pack(fill=tk.X, pady=(0, 8), padx=4)

        gen_params = [
            ("gen_max_tokens", "Max Tokens (server cap, empty=unlimited)", "str"),
            ("gen_temperature", "Temperature (empty=model default)", "str"),
            ("gen_top_p", "Top-P (empty=model default)", "str"),
            ("gen_top_k", "Top-K (-1=disabled, empty=model default)", "str"),
        ]
        self._build_param_section(gen_frame, gen_params)
        ttk.Label(
            gen_frame,
            text="(non-empty values override model generation_config.json defaults for ALL requests)",
            foreground="gray",
        ).grid(row=len(gen_params), column=0, columnspan=2, sticky=tk.W, padx=4, pady=2)

        # ---- CUDA Graph / Compilation ----
        cuda_frame = ttk.LabelFrame(scroll_frame, text="CUDA \u56fe\u4f18\u5316 / \u7f16\u8bd1", padding=8)
        cuda_frame.pack(fill=tk.X, pady=(0, 8), padx=4)

        cuda_params = [
            ("enforce_eager", "\u5f3a\u5236 Eager \u6a21\u5f0f (\u5173\u95ed CUDA \u56fe)", "bool"),
            ("cudagraph_capture_sizes", "CUDA \u56fe\u6355\u83b7\u5c3a\u5bf8 (\u9017\u53f7\u5206\u9694)", "str"),
            ("max_cudagraph_capture_size", "CUDA \u56fe\u6700\u5927\u6355\u83b7\u5c3a\u5bf8", "str"),
        ]
        self._build_param_section(cuda_frame, cuda_params)
        ttk.Label(
            cuda_frame,
            text="(\u7559\u7a7a=\u9ed8\u8ba4\u503c, \u4e0d\u52fe\u9009=CUDA\u56fe\u5df2\u5f00\u542f, \u52fe\u9009=\u5173\u95edCUDA\u56fe\u7528Eager\u6a21\u5f0f)",
            foreground="gray",
        ).grid(row=len(cuda_params), column=0, columnspan=2, sticky=tk.W, padx=4, pady=2)

        # ---- Memory / CPU Offload ----
        mem_frame = ttk.LabelFrame(scroll_frame, text="\u5185\u5b58 / CPU \u5378\u8f7d", padding=8)
        mem_frame.pack(fill=tk.X, pady=(0, 8), padx=4)

        mem_params = [
            ("cpu_offload_gb", "CPU \u5378\u8f7d (GB, 0=\u7981\u7528)", "int"),
            ("swap_space", "\u4ea4\u6362\u7a7a\u95f4 (GB, \u9ed8\u8ba4=4, V1\u7528RECOMPUTE)", "int"),
            ("kv_cache_memory_bytes", "KV Cache (GiB, empty=auto profiling)", "str"),
            ("calculate_kv_scales", "\u8ba1\u7b97 KV \u7f29\u653e\u56e0\u5b50", "bool"),
        ]
        self._build_param_section(mem_frame, mem_params)
        ttk.Label(
            mem_frame,
            text="(cpu_offload_gb=0 = \u4e0d\u7528CPU. swap_space=0 + V1\u5f15\u64ce = \u6700\u5c0f\u5316CPU\u5185\u5b58\u5360\u7528)",
            foreground="gray",
        ).grid(row=len(mem_params), column=0, columnspan=2, sticky=tk.W, padx=4, pady=2)

        # ---- Environment Variables ----
        env_frame = ttk.LabelFrame(scroll_frame, text="\u73af\u5883\u53d8\u91cf", padding=8)
        env_frame.pack(fill=tk.X, pady=(0, 8), padx=4)

        env_params = [
            ("vllm_use_v1", "VLLM_USE_V1", "bool"),
            ("vllm_use_flashinfer_moe_fp4", "VLLM_USE_FLASHINFER_MOE_FP4", "bool"),
            ("omp_num_threads", "OMP_NUM_THREADS", "int"),
            ("cuda_visible_devices", "CUDA_VISIBLE_DEVICES", "str"),
        ]
        self._build_param_section(env_frame, env_params)

        # ---- NCCL Settings ----
        nccl_frame = ttk.LabelFrame(scroll_frame, text="NCCL \u8bbe\u7f6e (Blackwell WSL2)", padding=8)
        nccl_frame.pack(fill=tk.X, pady=(0, 8), padx=4)

        nccl_params = [
            ("nccl_debug", "NCCL_DEBUG", "str"),
            ("nccl_ib_disable", "NCCL_IB_DISABLE", "int"),
            ("nccl_p2p_disable", "NCCL_P2P_DISABLE", "int"),
            ("nccl_shm_disable", "NCCL_SHM_DISABLE", "int"),
            ("nccl_nvls_enable", "NCCL_NVLS_ENABLE", "int"),
            ("nccl_cumem_enable", "NCCL_CUMEM_ENABLE", "int"),
            ("nccl_net_gdr_level", "NCCL_NET_GDR_LEVEL", "int"),
            ("nccl_socket_ifname", "NCCL_SOCKET_IFNAME", "str"),
        ]
        self._build_param_section(nccl_frame, nccl_params)

        # ---- Reset button + auto-save hint ----
        btn_row = ttk.Frame(scroll_frame)
        btn_row.pack(fill=tk.X, pady=8, padx=4)
        ttk.Button(btn_row, text="\u6062\u590d\u9ed8\u8ba4\u503c", command=self._on_reset_params).pack(side=tk.LEFT, padx=4)
        ttk.Label(
            btn_row,
            text="(\u53c2\u6570\u4fee\u6539\u540e\u5b9e\u65f6\u751f\u6548\uff0c\u65e0\u9700\u624b\u52a8\u5e94\u7528)",
            foreground="gray",
        ).pack(side=tk.LEFT, padx=8)

        # ---- CRITICAL warnings ----
        warn_frame = ttk.LabelFrame(scroll_frame, text="\u4e25\u91cd\u8b66\u544a", padding=8)
        warn_frame.pack(fill=tk.X, pady=(0, 8), padx=4)
        warnings_list = [
            "\u7981\u6b62\u6dfb\u52a0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (\u5bfc\u81f4\u591a GPU \u5d29\u6e83)",
            "\u7981\u6b62\u6dfb\u52a0 VLLM_WORKER_MULTIPROC_METHOD=spawn (\u7834\u574f WSL2 /dev/dxg fork)",
            "\u7981\u6b62\u6dfb\u52a0 CUDA_LAUNCH_BLOCKING (\u4e0d\u5fc5\u8981\u4e14\u53ef\u80fd\u5bfc\u81f4\u95ee\u9898)",
            "\u4fdd\u6301\u811a\u672c\u5e72\u51c0 - \u53ea\u4f7f\u7528\u539f\u59cb\u6210\u529f\u811a\u672c\u4e2d\u7684\u73af\u5883\u53d8\u91cf",
        ]
        for w in warnings_list:
            ttk.Label(warn_frame, text=f"  {w}", style="Error.TLabel", wraplength=900).pack(anchor=tk.W, pady=1)

    def _build_param_section(self, frame, params):
        """Build a grid of parameter widgets inside the given frame.

        For fields listed in DROPDOWN_OPTIONS, a Combobox is created instead
        of a plain Entry.  All variables use trace_add for auto-save.
        """
        for row_idx, (key, label, vtype) in enumerate(params):
            ttk.Label(frame, text=f"{label}:").grid(
                row=row_idx, column=0, sticky=tk.W, padx=4, pady=2,
            )
            if vtype == "bool":
                var = tk.BooleanVar(value=self.config[key])
                cb = ttk.Checkbutton(frame, variable=var)
                cb.grid(row=row_idx, column=1, sticky=tk.W, padx=4)
            else:
                var = tk.StringVar(value=str(self.config[key]))
                options = self.DROPDOWN_OPTIONS.get(key)
                if options:
                    combo = ttk.Combobox(
                        frame, textvariable=var, values=options, width=28,
                    )
                    combo.grid(row=row_idx, column=1, sticky=tk.W, padx=4)
                    self._combo_widgets[key] = combo
                else:
                    entry = ttk.Entry(frame, textvariable=var, width=30)
                    entry.grid(row=row_idx, column=1, sticky=tk.W, padx=4)
            # All variables: trace any write for auto-save
            var.trace_add("write", lambda *_a: self._on_param_auto_apply())
            self.param_vars[key] = (var, vtype)

    def _on_param_auto_apply(self):
        """Debounced auto-apply: saves config 600ms after last change."""
        if self._save_debounce_id is not None:
            self.root.after_cancel(self._save_debounce_id)
        self._save_debounce_id = self.root.after(600, self._do_auto_apply)

    def _do_auto_apply(self):
        """Actually apply parameter changes and save to config file."""
        self._save_debounce_id = None
        self._sync_config_from_ui()
        self._save_config()
        self._set_status("\u53c2\u6570\u5df2\u5e94\u7528", "Success.TLabel")

    # ── Tab 3: API Test ──

    def _build_api_tab(self, parent):
        """Build API testing tab."""
        top = ttk.Frame(parent)
        top.pack(fill=tk.X, padx=8, pady=8)

        input_frame = ttk.LabelFrame(top, text="\u8bf7\u6c42", padding=8)
        input_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(input_frame, text="\u63d0\u793a\u8bcd:").grid(row=0, column=0, sticky=tk.NW, padx=4, pady=4)
        self.api_prompt = scrolledtext.ScrolledText(input_frame, height=4, width=80, font=("Consolas", 10))
        self.api_prompt.grid(row=0, column=1, padx=4, pady=4, sticky=tk.EW)
        self.api_prompt.insert("1.0", "Hello, who are you? Reply briefly.")

        param_row = ttk.Frame(input_frame)
        param_row.grid(row=1, column=0, columnspan=2, sticky=tk.EW, padx=4, pady=4)

        ttk.Label(param_row, text="\u6700\u5927 Token:").pack(side=tk.LEFT, padx=4)
        self.api_max_tokens = ttk.Entry(param_row, width=8)
        self.api_max_tokens.insert(0, "256")
        self.api_max_tokens.pack(side=tk.LEFT, padx=4)

        ttk.Label(param_row, text="\u6e29\u5ea6:").pack(side=tk.LEFT, padx=4)
        self.api_temperature = ttk.Entry(param_row, width=8)
        self.api_temperature.insert(0, "0.7")
        self.api_temperature.pack(side=tk.LEFT, padx=4)

        ttk.Label(param_row, text="\u6838\u91c7\u6837:").pack(side=tk.LEFT, padx=4)
        self.api_top_p = ttk.Entry(param_row, width=8)
        self.api_top_p.insert(0, "0.9")
        self.api_top_p.pack(side=tk.LEFT, padx=4)

        self.btn_send = ttk.Button(param_row, text="\u53d1\u9001\u8bf7\u6c42", style="Big.TButton", command=self._on_api_send)
        self.btn_send.pack(side=tk.RIGHT, padx=4)

        self.btn_health = ttk.Button(param_row, text="\u5065\u5eb7\u68c0\u67e5", command=self._on_health_check)
        self.btn_health.pack(side=tk.RIGHT, padx=4)

        self.btn_models = ttk.Button(param_row, text="\u6a21\u578b\u5217\u8868", command=self._on_list_models)
        self.btn_models.pack(side=tk.RIGHT, padx=4)

        resp_frame = ttk.LabelFrame(parent, text="\u54cd\u5e94", padding=4)
        resp_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        self.api_response = scrolledtext.ScrolledText(
            resp_frame, height=20, font=("Consolas", 10),
            bg="#1e1e1e", fg="#d4d4d4", insertbackground="white",
        )
        self.api_response.pack(fill=tk.BOTH, expand=True)

        self.api_usage_label = ttk.Label(parent, text="\u7528\u91cf: --")
        self.api_usage_label.pack(padx=8, pady=(0, 8), anchor=tk.W)

    # ── Tab 4: Logs ──

    def _build_logs_tab(self, parent):
        """Build log viewer tab."""
        btn_frame = ttk.Frame(parent)
        btn_frame.pack(fill=tk.X, padx=8, pady=8)

        ttk.Button(btn_frame, text="\u5237\u65b0\u65e5\u5fd7 (\u6700\u540e50\u884c)", command=self._on_refresh_logs).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text="\u5b8c\u6574\u65e5\u5fd7", command=lambda: self._on_refresh_logs(full=True)).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text="\u6e05\u7a7a", command=self._on_clear_logs).pack(side=tk.LEFT, padx=4)

        self.log_view = scrolledtext.ScrolledText(
            parent, font=("Consolas", 9),
            bg="#0c0c0c", fg="#cccccc", insertbackground="white",
        )
        self.log_view.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

    # ──────────────────────────────────────────────────────────
    #  PowerShell Execution Helpers
    # ──────────────────────────────────────────────────────────

    def _run_ps_file(self, filepath, callback=None, timeout=120):
        """Run a .ps1 script file in a background thread."""
        def _worker():
            try:
                result = subprocess.run(
                    ["powershell", "-ExecutionPolicy", "Bypass", "-File", filepath],
                    capture_output=True, text=True, timeout=timeout,
                    encoding="utf-8", errors="replace",
                )
                output = result.stdout
                if result.stderr:
                    # Filter out WSL noise from stderr
                    stderr_lines = result.stderr.strip().split("\n")
                    real_errors = [
                        line for line in stderr_lines
                        if not self._is_wsl_noise(line)
                    ]
                    if real_errors:
                        output += "\n" + "\n".join(real_errors)
            except subprocess.TimeoutExpired:
                output = f"[\u8d85\u65f6] \u811a\u672c\u6267\u884c\u8d85\u65f6 ({timeout}\u79d2)"
            except Exception as e:
                output = f"[\u9519\u8bef] {e}"
            if callback:
                self.root.after(0, callback, output)
        threading.Thread(target=_worker, daemon=True).start()

    def _run_ps_inline(self, script, callback=None, timeout=120):
        """Run a PowerShell script string via -Command in a background thread."""
        def _worker():
            try:
                result = subprocess.run(
                    ["powershell", "-ExecutionPolicy", "Bypass", "-Command", script],
                    capture_output=True, text=True, timeout=timeout,
                    encoding="utf-8", errors="replace",
                )
                output = result.stdout
                if result.stderr:
                    stderr_lines = result.stderr.strip().split("\n")
                    real_errors = [
                        line for line in stderr_lines
                        if not self._is_wsl_noise(line)
                    ]
                    if real_errors:
                        output += "\n" + "\n".join(real_errors)
            except subprocess.TimeoutExpired:
                output = f"[\u8d85\u65f6] \u547d\u4ee4\u6267\u884c\u8d85\u65f6 ({timeout}\u79d2)"
            except Exception as e:
                output = f"[\u9519\u8bef] {e}"
            if callback:
                self.root.after(0, callback, output)
        threading.Thread(target=_worker, daemon=True).start()

    @staticmethod
    def _is_wsl_noise(line):
        """Check if a line is WSL stderr noise that should be filtered out."""
        noise_patterns = [
            "wsl:",
            "CategoryInfo",
            "FullyQualifiedErrorId",
            "PSComputerName",
            "NativeCommandError",
            "RemoteException",
            "localhost",
        ]
        stripped = line.strip()
        if not stripped:
            return True
        for pattern in noise_patterns:
            if pattern in stripped:
                return True
        return False

    def _console_append(self, text):
        """Append text to the console output widget with timestamp."""
        timestamp = time.strftime("%H:%M:%S")
        self.console.insert(tk.END, f"[{timestamp}] {text}\n")
        self.console.see(tk.END)

    def _set_status(self, text, style="Status.TLabel"):
        """Update the status bar label."""
        self.status_label.config(text=text, style=style)

    def _start_progress(self):
        self.progress.start(10)

    def _stop_progress(self):
        self.progress.stop()

    def _on_clear_console(self):
        """Clear the console output widget."""
        self.console.delete("1.0", tk.END)

    # ──────────────────────────────────────────────────────────
    #  Config Persistence
    # ──────────────────────────────────────────────────────────

    def _sync_config_from_ui(self):
        """Sync current UI values into self.config (in-memory only, no file I/O)."""
        self._apply_params_from_ui()
        if hasattr(self, "entry_ip"):
            self.config["remote_ip"] = self.entry_ip.get().strip()
        if hasattr(self, "entry_distro"):
            self.config["wsl_distro"] = self.entry_distro.get().strip()
        if hasattr(self, "entry_port"):
            self.config["port"] = int(self.entry_port.get().strip() or 8000)

    def _load_config(self):
        """Load config from JSON file, merging with DEFAULT_CONFIG."""
        if os.path.isfile(self.CONFIG_FILE):
            try:
                with open(self.CONFIG_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                self.config.update(saved)
                logger.info("Config loaded from %s", self.CONFIG_FILE)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Failed to load config: %s", exc)

    def _save_config(self):
        """Save current config to JSON file."""
        try:
            with open(self.CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(self.config, f, indent=2, ensure_ascii=False)
        except OSError as exc:
            logger.warning("Failed to save config: %s", exc)

    def _on_close(self):
        """Handle window close."""
        self.monitoring = False
        self._sync_config_from_ui()
        self._save_config()
        self.root.destroy()

    # ──────────────────────────────────────────────────────────
    #  Remote Model Scanner
    # ──────────────────────────────────────────────────────────

    def _on_scan_models(self):
        """Scan remote machine for model directories containing config.json."""
        ip = self.entry_ip.get().strip()
        distro = self.entry_distro.get().strip()
        if not ip:
            messagebox.showerror("\u9519\u8bef", "\u8bf7\u586b\u5199\u8fdc\u7a0b IP \u5730\u5740")
            return

        self.btn_scan_models.config(state="disabled")
        self.model_status_label.config(text="\u626b\u63cf\u4e2d...", foreground="orange")
        self._start_progress()
        self._console_append(f"\u626b\u63cf: \u6b63\u5728\u626b\u63cf {ip} \u4e0a\u7684\u6a21\u578b\u76ee\u5f55...")

        ps_content = (
            f'$remote = "{ip}"\n'
            f'$distro = "{distro}"\n'
            'Invoke-Command -ComputerName $remote -ScriptBlock {\n'
            '    param($d)\n'
            '    $env:WSL_UTF8 = "1"\n'
            '    $raw = wsl -d $d -- find /models -maxdepth 2'
            ' -name config.json -type f 2>&1\n'
            '    foreach ($line in $raw) {\n'
            '        $s = $line.ToString()\n'
            "        if ($s -match '/config\\.json') { Write-Host $s }\n"
            '    }\n'
            '} -ArgumentList $distro\n'
        )
        tmp = os.path.join(tempfile.gettempdir(), "scan_models_temp.ps1")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(ps_content)

        def _done(output):
            self.btn_scan_models.config(state="normal")
            self._stop_progress()
            try:
                os.remove(tmp)
            except OSError:
                pass
            self._parse_scan_results(output)

        self._run_ps_file(tmp, _done, timeout=30)

    def _parse_scan_results(self, raw_output):
        """Parse scanned model paths and update model_path dropdown."""
        paths = []
        for line in raw_output.strip().split("\n"):
            line = line.strip()
            # find output: /models/xxx/config.json -> extract directory
            if line.endswith("/config.json"):
                model_dir = line.rsplit("/config.json", 1)[0].rstrip("/")
                if model_dir and model_dir != "/models":
                    paths.append(model_dir + "/")
        if not paths:
            self.model_status_label.config(
                text="\u672a\u627e\u5230\u6a21\u578b", foreground="red",
            )
            self._console_append(
                "\u626b\u63cf: \u672a\u627e\u5230\u5305\u542b config.json \u7684\u6a21\u578b\u76ee\u5f55"
            )
            return

        # Update model_path combobox options
        if "model_path" in self._combo_widgets:
            self._combo_widgets["model_path"]["values"] = paths
        # Also update DROPDOWN_OPTIONS for future reference
        self.DROPDOWN_OPTIONS["model_path"] = paths

        self.model_status_label.config(
            text=f"\u627e\u5230 {len(paths)} \u4e2a\u6a21\u578b",
            foreground="green",
        )
        model_names = [p.rstrip("/").split("/")[-1] for p in paths]
        self._console_append(
            f"\u626b\u63cf: \u627e\u5230 {len(paths)} \u4e2a\u6a21\u578b - "
            + ", ".join(model_names)
        )

    # ──────────────────────────────────────────────────────────
    #  Remote Model Config Reader
    # ──────────────────────────────────────────────────────────

    def _on_read_model_config(self):
        """Handler for 'Read Model Config' button - reads config.json from remote."""
        ip = self.entry_ip.get().strip()
        distro = self.entry_distro.get().strip()
        model_path = self.config.get("model_path", "/models/Minimax2.1nvfp4/")
        if "model_path" in self.param_vars:
            model_path = self.param_vars["model_path"][0].get().strip()

        if not ip:
            messagebox.showerror("\u9519\u8bef", "\u8bf7\u586b\u5199\u8fdc\u7a0b IP \u5730\u5740")
            return

        self.btn_read_model.config(state="disabled")
        self.model_status_label.config(text="\u8bfb\u53d6\u4e2d...", foreground="orange")
        self._start_progress()
        self._console_append(
            f"\u6a21\u578b\u914d\u7f6e: \u6b63\u5728\u4ece {ip} \u8bfb\u53d6 {model_path}config.json"
        )

        config_path = model_path.rstrip("/") + "/config.json"
        ps_content = f"""$remote = "{ip}"
$distro = "{distro}"
Invoke-Command -ComputerName $remote -ScriptBlock {{
    param($d, $p)
    $env:WSL_UTF8 = "1"
    $raw = wsl -d $d -- bash -c "cat $p" 2>&1
    foreach ($line in $raw) {{
        $s = $line.ToString()
        if ($s -notmatch '^wsl:') {{ Write-Host $s }}
    }}
}} -ArgumentList $distro, "{config_path}"
"""
        tmp = os.path.join(tempfile.gettempdir(), "read_model_config_temp.ps1")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(ps_content)

        def _done(output):
            self.btn_read_model.config(state="normal")
            self._stop_progress()
            try:
                os.remove(tmp)
            except OSError:
                pass
            self._parse_model_config(output)

        self._run_ps_file(tmp, _done, timeout=30)

    def _parse_model_config(self, raw_output):
        """Parse the raw JSON output from remote model config.json."""
        try:
            # The output may contain non-JSON lines before the actual JSON
            # Find the first '{' and last '}' to extract JSON
            text = raw_output.strip()
            brace_start = text.find("{")
            brace_end = text.rfind("}")
            if brace_start == -1 or brace_end == -1:
                raise ValueError(f"No JSON found in output: {text[:200]}")
            json_text = text[brace_start:brace_end + 1]
            self.model_config = json.loads(json_text)
        except (json.JSONDecodeError, ValueError) as e:
            self.model_status_label.config(
                text=f"\u89e3\u6790\u5931\u8d25: {e}", foreground="red",
            )
            self._console_append(f"\u6a21\u578b\u914d\u7f6e: \u89e3\u6790\u5931\u8d25 - {e}")
            return

        # Update model info display labels
        self._update_model_info_display()

        # Update dependent dropdowns (max_model_len etc.)
        self._update_model_dependent_dropdowns()

        model_type = self.model_config.get("model_type", "unknown")
        n_layers = self.model_config.get("num_hidden_layers", "?")
        max_pos = self.model_config.get("max_position_embeddings", "?")
        self.model_status_label.config(
            text=f"\u5df2\u8bfb\u53d6: {model_type}, {n_layers}\u5c42, \u6700\u5927{max_pos}",
            foreground="green",
        )
        self._console_append(
            f"\u6a21\u578b\u914d\u7f6e: \u6210\u529f\u8bfb\u53d6 - {model_type}, "
            f"{n_layers} \u5c42, max_pos={max_pos}"
        )

    def _update_model_info_display(self):
        """Update the model info labels with values from model_config."""
        for cfg_key, _display_label in self.MODEL_INFO_FIELDS:
            lbl = self._model_info_labels.get(cfg_key)
            if not lbl:
                continue
            value = self.model_config.get(cfg_key, "--")
            if isinstance(value, list):
                value = ", ".join(str(v) for v in value)
            lbl.config(text=str(value))

    def _update_model_dependent_dropdowns(self):
        """Update dropdown options based on model config values.

        Key behavior:
        - max_model_len: puts actual max_position_embeddings as first option,
          then common fractions (half, quarter, etc.)
        - dtype: inserts model's torch_dtype if not already in the list
        """
        mc = self.model_config

        # -- max_model_len dropdown --
        max_pos = mc.get("max_position_embeddings")
        if max_pos and "max_model_len" in self._combo_widgets:
            max_pos = int(max_pos)
            # Build options: auto first, then model-based sizes
            smart_options = ["auto"]
            for divisor in [1, 2, 4, 8]:
                smart_options.append(str(max_pos // divisor))
            for fixed in [32768, 16384, 8192]:
                if str(fixed) not in smart_options:
                    smart_options.append(str(fixed))
            self._combo_widgets["max_model_len"]["values"] = smart_options
            # Only auto-correct numeric values that exceed model max
            current_val = self.param_vars["max_model_len"][0].get()
            if current_val != "auto":
                try:
                    if int(current_val) > max_pos:
                        self.param_vars["max_model_len"][0].set(str(max_pos))
                        self._console_append(
                            f"\u6a21\u578b\u914d\u7f6e: max_model_len \u81ea\u52a8\u4fee\u6b63 "
                            f"{current_val} -> {max_pos} (\u6a21\u578b\u4e0a\u9650)"
                        )
                except ValueError:
                    pass

        # -- dtype dropdown: add model's torch_dtype if missing --
        torch_dtype = mc.get("torch_dtype")
        if torch_dtype and "dtype" in self._combo_widgets:
            current_options = list(self._combo_widgets["dtype"]["values"])
            if torch_dtype not in current_options:
                current_options.insert(1, torch_dtype)
                self._combo_widgets["dtype"]["values"] = current_options

        # -- pipeline_parallel_size: show layer count hint --
        n_layers = mc.get("num_hidden_layers")
        if n_layers and "pipeline_parallel_size" in self._combo_widgets:
            pp_options = []
            for pp in [1, 2, 3, 4]:
                if n_layers % pp == 0:
                    layers_per = n_layers // pp
                    pp_options.append(f"{pp}")
                else:
                    # Uneven split
                    base = n_layers // pp
                    remainder = n_layers % pp
                    pp_options.append(f"{pp}")
            self._combo_widgets["pipeline_parallel_size"]["values"] = pp_options

        # -- kv_cache_memory_bytes: auto-calculate recommended GiB --
        # vLLM PP mode bug: validation uses ALL layers instead of per-rank
        # layers when kv_cache_memory_bytes is set. Calculate the minimum
        # GiB needed to pass the (buggy) check for the full model context.
        n_layers = mc.get("num_hidden_layers")
        n_kv_heads = mc.get("num_key_value_heads")
        hidden_size = mc.get("hidden_size")
        n_attn_heads = mc.get("num_attention_heads")
        max_pos = mc.get("max_position_embeddings")
        if (n_layers and n_kv_heads and hidden_size and n_attn_heads
                and max_pos
                and "kv_cache_memory_bytes" in self._combo_widgets):
            head_dim = int(hidden_size) // int(n_attn_heads)
            kv_dtype = self.config.get("kv_cache_dtype", "auto")
            dtype_size = 1 if "fp8" in kv_dtype else 2
            # Total KV per token across ALL layers (what vLLM checks)
            kv_per_token_all = (int(n_layers) * 2 * int(n_kv_heads)
                                * head_dim * dtype_size)
            # Minimum bytes for max context
            min_bytes = int(max_pos) * kv_per_token_all
            # Convert to GiB with 5% margin, round up
            recommended_gib = math.ceil(min_bytes * 1.05 / (1024 ** 3))
            # Build smart dropdown: recommended first, then standard sizes
            smart_options = [""]
            rec_label = str(recommended_gib)
            if rec_label not in smart_options:
                smart_options.append(rec_label)
            for size in [8, 10, 12, 16, 20, 24, 28, 32, 40, 48]:
                s = str(size)
                if s not in smart_options:
                    smart_options.append(s)
            self._combo_widgets["kv_cache_memory_bytes"]["values"] = (
                smart_options
            )
            # Per-rank actual usage (for info only)
            pp_size = int(self.config.get("pipeline_parallel_size", 1))
            layers_per_rank = int(n_layers) // pp_size
            actual_per_rank_gib = (
                int(max_pos) * layers_per_rank * 2
                * int(n_kv_heads) * head_dim * dtype_size / (1024 ** 3)
            )
            self._console_append(
                f"KV Cache: recommended >= {recommended_gib} GiB "
                f"(vLLM PP validation uses all {n_layers} layers = "
                f"{min_bytes / (1024**3):.1f} GiB, "
                f"actual per-rank ~{actual_per_rank_gib:.1f} GiB)"
            )

        # -- Auto-switch tool_call_parser & reasoning_parser by model_type --
        model_type = mc.get("model_type", "")
        preset = self.MODEL_PARSER_PRESETS.get(model_type)
        if preset:
            changed = []
            for pkey in ("tool_call_parser", "reasoning_parser"):
                rec_val = preset.get(pkey, "")
                if not rec_val:
                    continue
                if pkey in self.param_vars:
                    old_val = self.param_vars[pkey][0].get()
                    if old_val != rec_val:
                        self.param_vars[pkey][0].set(rec_val)
                        changed.append(f"{pkey}: {old_val} -> {rec_val}")
            if changed:
                self._console_append(
                    f"\u6a21\u578b\u914d\u7f6e: \u89e3\u6790\u5668\u81ea\u52a8\u5207\u6362 ({model_type}) - "
                    + ", ".join(changed)
                )
            else:
                self._console_append(
                    f"\u6a21\u578b\u914d\u7f6e: \u89e3\u6790\u5668\u5df2\u5339\u914d ({model_type}) - "
                    f"tool={preset.get('tool_call_parser', '')}, "
                    f"reasoning={preset.get('reasoning_parser', '')}"
                )
        elif model_type:
            self._console_append(
                f"\u6a21\u578b\u914d\u7f6e: \u672a\u77e5\u6a21\u578b\u7c7b\u578b '{model_type}', "
                f"\u8bf7\u624b\u52a8\u9009\u62e9 tool_call_parser \u548c reasoning_parser"
            )

    # ──────────────────────────────────────────────────────────
    #  Deploy & Monitor Actions
    # ──────────────────────────────────────────────────────────

    def _on_deploy(self):
        """Deploy the service: generate script -> upload -> start task."""
        ip = self.entry_ip.get().strip()
        distro = self.entry_distro.get().strip()
        if not ip:
            messagebox.showerror("\u9519\u8bef", "\u8bf7\u586b\u5199\u8fdc\u7a0b IP \u5730\u5740")
            return
        if self._deploying:
            messagebox.showwarning("\u63d0\u793a", "\u90e8\u7f72\u6b63\u5728\u8fdb\u884c\u4e2d")
            return

        self._deploying = True
        self.btn_deploy.config(state="disabled")
        self._set_status("\u90e8\u7f72\u4e2d...", "Warning.TLabel")
        self._start_progress()
        dev_count = int(self.config["tensor_parallel_size"]) * int(self.config["pipeline_parallel_size"])
        self._console_append(f"\u90e8\u7f72: \u5f00\u59cb\u5411 {ip} \u90e8\u7f72 {dev_count}-GPU \u670d\u52a1")

        # Step 1: Generate launch script from current params
        self._apply_params_from_ui()
        script_content = self._generate_launch_script()

        # Step 2: Save launch script locally (temp file)
        local_script = os.path.join(tempfile.gettempdir(), "launch_minimax_3gpu.sh")
        with open(local_script, "w", encoding="utf-8", newline="\n") as f:
            f.write(script_content)
        self._console_append(f"\u90e8\u7f72: \u542f\u52a8\u811a\u672c\u5df2\u751f\u6210 ({len(script_content)} \u5b57\u8282)")

        # Step 3: Build deploy PS1, save to temp, execute
        deploy_ps = self._build_deploy_ps1(ip, distro, local_script)
        deploy_file = os.path.join(tempfile.gettempdir(), "deploy_minimax_temp.ps1")
        with open(deploy_file, "w", encoding="utf-8") as f:
            f.write(deploy_ps)

        def _done(output):
            self._deploying = False
            self.btn_deploy.config(state="normal")
            self._stop_progress()
            # Clean up temp deploy file
            try:
                os.remove(deploy_file)
            except OSError:
                pass
            # Show filtered output
            clean_lines = [
                line for line in output.strip().split("\n")
                if line.strip()
            ]
            for line in clean_lines:
                self._console_append(f"  {line.strip()}")

            if "DEPLOY_COMPLETE" in output:
                self._set_status("\u90e8\u7f72\u6210\u529f - \u6a21\u578b\u52a0\u8f7d\u4e2d (~2\u5206\u949f)...", "Success.TLabel")
                self._console_append("\u90e8\u7f72: \u6210\u529f! \u6a21\u578b\u52a0\u8f7d\u7ea6\u9700 2 \u5206\u949f")
                self._console_append("\u90e8\u7f72: \u8bf7\u7528 '\u68c0\u67e5\u72b6\u6001' \u6216 '\u5f00\u59cb\u76d1\u63a7' \u89c2\u5bdf\u8fdb\u5ea6")
            elif "TASK_STARTED" in output:
                self._set_status("\u4efb\u52a1\u5df2\u542f\u52a8 - \u7b49\u5f85\u4e2d...", "Warning.TLabel")
                self._console_append("\u90e8\u7f72: \u4efb\u52a1\u5df2\u6ce8\u518c, \u7b49\u5f85\u6a21\u578b\u52a0\u8f7d")
            else:
                self._set_status("\u90e8\u7f72\u53ef\u80fd\u5931\u8d25 - \u8bf7\u68c0\u67e5\u8f93\u51fa", "Error.TLabel")
                self._console_append("\u90e8\u7f72: \u8b66\u544a - \u672a\u68c0\u6d4b\u5230\u6210\u529f\u6807\u8bb0")

        self._run_ps_file(deploy_file, _done, timeout=180)

    def _build_deploy_ps1(self, ip, distro, local_script_path):
        """Build the PowerShell deploy script content.

        This embeds the full deploy workflow:
        1. Stop old task + WSL shutdown
        2. Upload launch script bytes to remote
        3. Copy into WSL filesystem
        4. Create bat wrapper + scheduled task
        """
        # Escape backslashes for PS string
        local_path_escaped = local_script_path.replace("\\", "\\\\")
        remote_desktop = "C:\\Users\\Administrator\\Desktop"

        ps_lines = [
            f'$remote = "{ip}"',
            f'$distro = "{distro}"',
            f'$localScript = "{local_path_escaped}"',
            "",
            "# Step 1: Cleanup old task",
            "Write-Host 'STEP1_CLEANUP'",
            "Invoke-Command -ComputerName $remote -ScriptBlock {",
            "    Unregister-ScheduledTask -TaskName 'ServeMiniMax' -Confirm:$false -ErrorAction SilentlyContinue",
            "    wsl --shutdown 2>$null",
            "}",
            "Start-Sleep -Seconds 10",
            "",
            "# Step 2: Upload script bytes",
            "Write-Host 'STEP2_UPLOAD'",
            "$bytes = [System.IO.File]::ReadAllBytes($localScript)",
            '$text = [System.Text.Encoding]::UTF8.GetString($bytes) -replace "`r`n", "`n"',
            "$bytes = [System.Text.Encoding]::UTF8.GetBytes($text)",
            "",
            "Invoke-Command -ComputerName $remote -ScriptBlock {",
            "    param($b)",
            f'    [System.IO.File]::WriteAllBytes("{remote_desktop}\\launch_minimax_3gpu.sh", $b)',
            "} -ArgumentList (,$bytes)",
            "",
            "# Step 3: Copy into WSL",
            "Write-Host 'STEP3_WSL_COPY'",
            "Invoke-Command -ComputerName $remote -ScriptBlock {",
            "    param($d)",
            "    $env:WSL_UTF8 = '1'",
            "    $out = wsl -d $d -- bash -c 'cp /mnt/c/Users/Administrator/Desktop/launch_minimax_3gpu.sh /opt/launch_minimax_3gpu.sh && chmod +x /opt/launch_minimax_3gpu.sh && echo SCRIPT_DEPLOYED' 2>&1",
            "    foreach ($line in $out) {",
            "        $s = $line.ToString()",
            "        if ($s -notmatch '^wsl:') { Write-Host $s }",
            "    }",
            "} -ArgumentList $distro",
            "",
            "# Step 4: Create bat wrapper and scheduled task",
            "Write-Host 'STEP4_TASK'",
            "Invoke-Command -ComputerName $remote -ScriptBlock {",
            "    param($d)",
            '    $bat = @"',
            "@echo off",
            f'echo MiniMax 3GPU serve started at %date% %time% > {remote_desktop}\\minimax_output.txt',
            f'echo MiniMax 3GPU serve started at %date% %time% > {remote_desktop}\\minimax_status.txt',
            f'wsl -d {distro} -- bash /opt/launch_minimax_3gpu.sh >> {remote_desktop}\\minimax_output.txt 2>&1',
            f'echo MiniMax 3GPU serve ended at %date% %time% >> {remote_desktop}\\minimax_status.txt',
            '"@',
            f'    Set-Content -Path "{remote_desktop}\\run_minimax.bat" -Value $bat -Encoding ASCII',
            f'    Remove-Item "{remote_desktop}\\minimax_output.txt" -ErrorAction SilentlyContinue',
            f'    Remove-Item "{remote_desktop}\\minimax_status.txt" -ErrorAction SilentlyContinue',
            "",
            "    $action = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument '/c C:\\Users\\Administrator\\Desktop\\run_minimax.bat'",
            "    $trigger = New-ScheduledTaskTrigger -Once -At ((Get-Date).AddSeconds(3))",
            "    Register-ScheduledTask -TaskName 'ServeMiniMax' -Action $action -Trigger $trigger -User 'Administrator' -RunLevel Highest -Force | Out-Null",
            "    Write-Host 'TASK_STARTED'",
            "} -ArgumentList $distro",
            "",
            "Write-Host 'DEPLOY_COMPLETE'",
        ]
        return "\n".join(ps_lines)

    def _on_stop(self):
        """Stop the running service on the remote machine."""
        ip = self.entry_ip.get().strip()
        self._set_status("\u505c\u6b62\u4e2d...", "Warning.TLabel")
        self._start_progress()
        self._console_append(f"\u505c\u6b62: \u6b63\u5728\u5411 {ip} \u53d1\u9001\u505c\u6b62\u547d\u4ee4")

        # Write temp PS1 to avoid variable escaping issues
        ps_content = f"""$remote = "{ip}"
Invoke-Command -ComputerName $remote -ScriptBlock {{
    Unregister-ScheduledTask -TaskName 'ServeMiniMax' -Confirm:$false -ErrorAction SilentlyContinue
    wsl --shutdown 2>$null
    Write-Host 'SERVICE_STOPPED'
}}
"""
        tmp = os.path.join(tempfile.gettempdir(), "stop_minimax_temp.ps1")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(ps_content)

        def _done(output):
            self._stop_progress()
            try:
                os.remove(tmp)
            except OSError:
                pass
            if "SERVICE_STOPPED" in output:
                self._set_status("\u670d\u52a1\u5df2\u505c\u6b62", "Status.TLabel")
                self._console_append("\u505c\u6b62: \u670d\u52a1\u5df2\u6210\u529f\u505c\u6b62")
            else:
                self._set_status("\u505c\u6b62\u547d\u4ee4\u5df2\u53d1\u9001", "Warning.TLabel")
                self._console_append(f"\u505c\u6b62: {output.strip()}")

        self._run_ps_file(tmp, _done, timeout=60)

    def _on_check_status(self):
        """Check API health endpoint to see if the service is running."""
        ip = self.entry_ip.get().strip()
        port = self.entry_port.get().strip()
        self._set_status("\u68c0\u67e5\u4e2d...", "Warning.TLabel")
        self._start_progress()

        def _check_api():
            try:
                url = f"http://{ip}:{port}/health"
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    status_code = resp.status
                self.root.after(0, _api_result, True, f"HTTP {status_code}")
            except urllib.error.URLError as e:
                self.root.after(0, _api_result, False, str(e.reason))
            except Exception as e:
                self.root.after(0, _api_result, False, str(e))

        def _api_result(ok, msg):
            self._stop_progress()
            if ok:
                self._set_status("\u670d\u52a1\u8fd0\u884c\u4e2d", "Success.TLabel")
                self._console_append(f"\u72b6\u6001: API \u6b63\u5e38 ({msg})")
            else:
                self._set_status("\u670d\u52a1\u65e0\u54cd\u5e94", "Error.TLabel")
                self._console_append(f"\u72b6\u6001: API \u65e0\u6cd5\u8fde\u63a5 ({msg})")

        threading.Thread(target=_check_api, daemon=True).start()

    def _on_gpu_check(self, silent=False):
        """Check GPU memory usage on the remote machine.

        Args:
            silent: If True, only update GPU bars without printing to console.
                    Used by the auto-monitor to avoid flooding the console.
        """
        ip = self.entry_ip.get().strip()
        distro = self.entry_distro.get().strip()
        if not silent:
            self._start_progress()

        # Write temp PS1 for clean variable handling
        ps_content = f"""$remote = "{ip}"
$distro = "{distro}"
Invoke-Command -ComputerName $remote -ScriptBlock {{
    param($d)
    $env:WSL_UTF8 = "1"
    $raw = wsl -d $d -- bash -c 'nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader' 2>&1
    foreach ($line in $raw) {{
        $s = $line.ToString()
        if ($s -match '^\d') {{ Write-Host $s }}
    }}
}} -ArgumentList $distro
"""
        tmp = os.path.join(tempfile.gettempdir(), "gpu_check_temp.ps1")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(ps_content)

        def _done(output):
            if not silent:
                self._stop_progress()
            try:
                os.remove(tmp)
            except OSError:
                pass
            # Parse and update GPU bars
            self._parse_gpu_info(output)
            # Update timestamp
            ts = time.strftime("%H:%M:%S")
            self.gpu_timestamp.config(text=f"\u6700\u540e\u66f4\u65b0: {ts}")
            # Only print to console on manual check
            if not silent:
                lines = [l.strip() for l in output.strip().split("\n") if l.strip()]
                if lines:
                    self._console_append("GPU: " + " | ".join(lines))
                else:
                    self._console_append("GPU: \u672a\u6536\u5230\u6570\u636e")

        self._run_ps_file(tmp, _done, timeout=30)

    def _parse_gpu_info(self, output):
        """Parse nvidia-smi CSV output and update GPU progress bars."""
        lines = [l.strip() for l in output.strip().split("\n") if l.strip()]
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                try:
                    idx = int(parts[0].strip())
                    used = int(parts[1].replace("MiB", "").strip())
                    total = int(parts[2].replace("MiB", "").strip())
                    pct = (used / total * 100) if total > 0 else 0
                    if idx < len(self.gpu_labels):
                        self.gpu_labels[idx]["bar"]["value"] = pct
                        self.gpu_labels[idx]["label"].config(
                            text=f"{used} MiB / {total} MiB ({pct:.1f}%)")
                except (ValueError, IndexError):
                    pass

    def _on_toggle_monitor(self):
        """Toggle automatic GPU monitoring every 10 seconds."""
        if self.monitoring:
            self.monitoring = False
            self.btn_monitor.config(text="\u5f00\u59cb\u76d1\u63a7")
            self._console_append("\u76d1\u63a7: \u5df2\u505c\u6b62")
        else:
            self.monitoring = True
            self.btn_monitor.config(text="\u505c\u6b62\u76d1\u63a7")
            self._console_append("\u76d1\u63a7: \u5df2\u542f\u52a8 (GPU \u72b6\u6001\u6bcf10\u79d2\u66f4\u65b0)")
            self._monitor_loop()

    def _monitor_loop(self):
        """Background monitoring loop - silent GPU bar updates only."""
        if not self.monitoring:
            return
        self._on_gpu_check(silent=True)
        self.root.after(10000, self._monitor_loop)

    # ──────────────────────────────────────────────────────────
    #  Script Generation
    # ──────────────────────────────────────────────────────────

    def _on_generate_script(self):
        """Generate launch script from current parameters and save to Desktop."""
        self._apply_params_from_ui()
        script_content = self._generate_launch_script()
        script_path = os.path.join(self.PANEL_DIR, self.config["script_name"])

        with open(script_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(script_content)

        self._console_append(f"\u751f\u6210: \u811a\u672c\u5df2\u4fdd\u5b58\u5230 {script_path}")
        self._set_status(f"\u811a\u672c\u5df2\u4fdd\u5b58: {script_path}", "Success.TLabel")

    def _generate_launch_script(self):
        """Generate the bash launch script content from current config."""
        c = self.config
        # Dynamically compute GPU count and CUDA_VISIBLE_DEVICES from TP * PP
        gpu_count = int(c["tensor_parallel_size"]) * int(c["pipeline_parallel_size"])
        cuda_devices = ",".join(str(i) for i in range(gpu_count))
        lines = [
            "#!/bin/bash",
            f"# MiniMax-M2.1-NVFP4 Launch Script - {gpu_count} GPU Configuration",
            "# Author: eddy",
            f"# Model: 115B MoE with NVFP4 quantization on {gpu_count}x RTX PRO 6000 Blackwell",
            f"# Strategy: TP={c['tensor_parallel_size']}, PP={c['pipeline_parallel_size']}"
            + (", EP enabled" if c["enable_expert_parallel"] else ""),
            "",
            f"source {c['venv_path']}",
            f"export CUDA_HOME={c['cuda_home']}",
            'export PATH="${CUDA_HOME}/bin:${PATH}"',
            "",
            "# MiniMax recommended env vars",
            f"export VLLM_USE_V1={'1' if c['vllm_use_v1'] else '0'}",
            f"export VLLM_USE_FLASHINFER_MOE_FP4={'1' if c['vllm_use_flashinfer_moe_fp4'] else '0'}",
            f"export OMP_NUM_THREADS={c['omp_num_threads']}",
            "export SAFETENSORS_FAST_GPU=1",
            "export CUDA_DEVICE_ORDER=PCI_BUS_ID",
            f"export CUDA_VISIBLE_DEVICES={cuda_devices}",
            "",
            "# NCCL settings for Blackwell GPUs in WSL2",
            f"export NCCL_DEBUG={c['nccl_debug']}",
            f"export NCCL_IB_DISABLE={c['nccl_ib_disable']}",
            f"export NCCL_P2P_DISABLE={c['nccl_p2p_disable']}",
            f"export NCCL_SHM_DISABLE={c['nccl_shm_disable']}",
            f"export NCCL_NVLS_ENABLE={c['nccl_nvls_enable']}",
            f"export NCCL_CUMEM_ENABLE={c['nccl_cumem_enable']}",
            f"export NCCL_NET_GDR_LEVEL={c['nccl_net_gdr_level']}",
            f"export NCCL_SOCKET_IFNAME={c['nccl_socket_ifname']}",
            "",
            'echo "============================================"',
            f'echo " MiniMax-M2.1-NVFP4 vLLM Serving ({gpu_count} GPU)"',
            f'echo " Model: {c["model_path"]}"',
            f'echo " TP={c["tensor_parallel_size"]}, PP={c["pipeline_parallel_size"]}'
            + (", EP" if c["enable_expert_parallel"] else "")
            + f', GPU {cuda_devices}, NVFP4+FP8 KV"',
            'echo " Started at: $(date)"',
            'echo "============================================"',
            "",
        ]

        # Build vllm serve command arguments
        serve_parts = []
        serve_parts.append(f"vllm serve {c['model_path']}")
        serve_parts.append(f"  --tensor-parallel-size {c['tensor_parallel_size']}")
        serve_parts.append(f"  --pipeline-parallel-size {c['pipeline_parallel_size']}")
        if c["enable_expert_parallel"]:
            serve_parts.append("  --enable-expert-parallel")
        if c["trust_remote_code"]:
            serve_parts.append("  --trust-remote-code")
        serve_parts.append(f"  --dtype {c['dtype']}")
        serve_parts.append(f"  --kv-cache-dtype {c['kv_cache_dtype']}")
        serve_parts.append(f"  --host {c['host']}")
        serve_parts.append(f"  --port {c['port']}")
        serve_parts.append(f"  --gpu-memory-utilization {c['gpu_memory_utilization']}")
        if str(c['max_model_len']).lower() != "auto":
            serve_parts.append(f"  --max-model-len {c['max_model_len']}")
        serve_parts.append(f"  --max-num-seqs {c['max_num_seqs']}")
        serve_parts.append(f"  --max-num-batched-tokens {c['max_num_batched_tokens']}")
        if c["enable_chunked_prefill"]:
            serve_parts.append("  --enable-chunked-prefill")
        if c["enable_prefix_caching"]:
            serve_parts.append("  --enable-prefix-caching")
        # CUDA Graph / Compilation
        if c.get("enforce_eager", False):
            serve_parts.append("  --enforce-eager")
        if c.get("cudagraph_capture_sizes", ""):
            serve_parts.append(f"  --cudagraph-capture-sizes {c['cudagraph_capture_sizes']}")
        if c.get("max_cudagraph_capture_size", ""):
            serve_parts.append(f"  --max-cudagraph-capture-size {c['max_cudagraph_capture_size']}")
        # Memory / CPU offload (always pass 0 on WSL2 to prevent UVA crash)
        serve_parts.append(f"  --cpu-offload-gb {c.get('cpu_offload_gb', 0)}")
        swap = c.get("swap_space", 4)
        if swap != 4:
            serve_parts.append(f"  --swap-space {swap}")
        kv_mem_raw = str(c.get("kv_cache_memory_bytes", "")).strip()
        if kv_mem_raw:
            try:
                kv_gib = float(kv_mem_raw)
                kv_bytes = int(kv_gib * 1024 ** 3)
                serve_parts.append(f"  --kv-cache-memory-bytes {kv_bytes}")
            except ValueError:
                # Fallback: treat as raw bytes if not a GiB number
                serve_parts.append(f"  --kv-cache-memory-bytes {kv_mem_raw}")
        if c.get("calculate_kv_scales", False):
            serve_parts.append("  --calculate-kv-scales")
        # Tool choice
        if c["enable_auto_tool_choice"]:
            serve_parts.append("  --enable-auto-tool-choice")
        serve_parts.append(f"  --tool-call-parser {c['tool_call_parser']}")
        if c.get("reasoning_parser", ""):
            serve_parts.append(f"  --reasoning-parser {c['reasoning_parser']}")
        # --override-generation-config: collect non-empty gen_* params
        gen_override = {}
        gen_max_tok = str(c.get("gen_max_tokens", "")).strip()
        if gen_max_tok:
            try:
                gen_override["max_new_tokens"] = int(gen_max_tok)
            except ValueError:
                pass
        gen_temp = str(c.get("gen_temperature", "")).strip()
        if gen_temp:
            try:
                gen_override["temperature"] = float(gen_temp)
            except ValueError:
                pass
        gen_tp = str(c.get("gen_top_p", "")).strip()
        if gen_tp:
            try:
                gen_override["top_p"] = float(gen_tp)
            except ValueError:
                pass
        gen_tk = str(c.get("gen_top_k", "")).strip()
        if gen_tk:
            try:
                gen_override["top_k"] = int(gen_tk)
            except ValueError:
                pass
        if gen_override:
            override_json = json.dumps(gen_override, separators=(",", ":"))
            serve_parts.append(f"  --override-generation-config '{override_json}'")

        # Join with backslash continuation
        serve_cmd = " \\\n".join(serve_parts)
        lines.append(serve_cmd)
        lines.append("")
        return "\n".join(lines)

    # ──────────────────────────────────────────────────────────
    #  Parameter Actions
    # ──────────────────────────────────────────────────────────

    def _apply_params_from_ui(self):
        """Read parameter values from UI widgets into config dict."""
        for key, (var, vtype) in self.param_vars.items():
            try:
                if vtype == "bool":
                    self.config[key] = var.get()
                elif vtype == "int":
                    self.config[key] = int(var.get())
                elif vtype == "float":
                    self.config[key] = float(var.get())
                else:
                    self.config[key] = var.get()
            except (ValueError, tk.TclError):
                pass

    def _on_apply_params(self):
        """Apply parameter changes from the Parameters tab."""
        self._apply_params_from_ui()
        self._console_append("\u53c2\u6570: \u914d\u7f6e\u5df2\u66f4\u65b0")
        self._set_status("\u53c2\u6570\u5df2\u5e94\u7528", "Success.TLabel")

    def _on_reset_params(self):
        """Reset all parameters to their default values."""
        self.config = dict(self.DEFAULT_CONFIG)
        for key, (var, vtype) in self.param_vars.items():
            if key in self.config:
                if vtype == "bool":
                    var.set(self.config[key])
                else:
                    var.set(str(self.config[key]))
        self._console_append("\u53c2\u6570: \u5df2\u6062\u590d\u9ed8\u8ba4\u503c")
        self._set_status("\u53c2\u6570\u5df2\u91cd\u7f6e", "Status.TLabel")

    # ──────────────────────────────────────────────────────────
    #  API Test Actions
    # ──────────────────────────────────────────────────────────

    def _on_api_send(self):
        """Send a chat completion request to the vLLM API."""
        ip = self.entry_ip.get().strip()
        port = self.entry_port.get().strip()
        prompt = self.api_prompt.get("1.0", tk.END).strip()
        if not prompt:
            messagebox.showwarning("\u63d0\u793a", "\u8bf7\u8f93\u5165\u63d0\u793a\u8bcd")
            return

        try:
            max_tokens = int(self.api_max_tokens.get().strip())
        except ValueError:
            max_tokens = 256
        try:
            temperature = float(self.api_temperature.get().strip())
        except ValueError:
            temperature = 0.7
        try:
            top_p = float(self.api_top_p.get().strip())
        except ValueError:
            top_p = 0.9

        self.api_response.delete("1.0", tk.END)
        self.api_response.insert(tk.END, "\u53d1\u9001\u4e2d...\n")
        self.api_usage_label.config(text="\u7528\u91cf: \u53d1\u9001\u4e2d...")
        self._start_progress()
        self.btn_send.config(state="disabled")

        def _worker():
            try:
                url = f"http://{ip}:{port}/v1/chat/completions"
                body = json.dumps({
                    "model": self.config["model_path"],
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                }).encode("utf-8")
                req = urllib.request.Request(
                    url, data=body, method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                self.root.after(0, _on_response, data, None)
            except Exception as e:
                self.root.after(0, _on_response, None, str(e))

        def _on_response(data, error):
            self._stop_progress()
            self.btn_send.config(state="normal")
            self.api_response.delete("1.0", tk.END)
            if error:
                self.api_response.insert(tk.END, f"ERROR: {error}\n")
                self.api_usage_label.config(text="\u7528\u91cf: \u8bf7\u6c42\u5931\u8d25")
                return
            if data and "choices" in data:
                content = data["choices"][0].get("message", {}).get("content", "")
                self.api_response.insert(tk.END, content)
                usage = data.get("usage", {})
                prompt_tokens = usage.get("prompt_tokens", 0)
                completion_tokens = usage.get("completion_tokens", 0)
                total_tokens = usage.get("total_tokens", 0)
                self.api_usage_label.config(
                    text=f"\u7528\u91cf: \u63d0\u793a={prompt_tokens}, \u751f\u6210={completion_tokens}, \u603b\u8ba1={total_tokens}")
            else:
                self.api_response.insert(tk.END, json.dumps(data, indent=2, ensure_ascii=False))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_health_check(self):
        """Check the API health endpoint."""
        ip = self.entry_ip.get().strip()
        port = self.entry_port.get().strip()
        self.api_response.delete("1.0", tk.END)
        self.api_response.insert(tk.END, "\u68c0\u67e5\u5065\u5eb7\u72b6\u6001...\n")

        def _worker():
            try:
                url = f"http://{ip}:{port}/health"
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=10) as resp:
                    body = resp.read().decode("utf-8")
                    self.root.after(
                        0, lambda: self.api_response.insert(tk.END, f"HTTP {resp.status}\n{body}\n"))
            except Exception as e:
                self.root.after(
                    0, lambda: self.api_response.insert(tk.END, f"Error: {e}\n"))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_list_models(self):
        """List available models on the vLLM API."""
        ip = self.entry_ip.get().strip()
        port = self.entry_port.get().strip()
        self.api_response.delete("1.0", tk.END)
        self.api_response.insert(tk.END, "\u83b7\u53d6\u6a21\u578b\u5217\u8868...\n")

        def _worker():
            try:
                url = f"http://{ip}:{port}/v1/models"
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    text = json.dumps(data, indent=2, ensure_ascii=False)
                    self.root.after(
                        0, lambda: self.api_response.insert(tk.END, text + "\n"))
            except Exception as e:
                self.root.after(
                    0, lambda: self.api_response.insert(tk.END, f"Error: {e}\n"))

        threading.Thread(target=_worker, daemon=True).start()

    # ──────────────────────────────────────────────────────────
    #  Log Actions
    # ──────────────────────────────────────────────────────────

    def _on_refresh_logs(self, full=False):
        """Fetch vLLM output logs from the remote machine."""
        ip = self.entry_ip.get().strip()
        tail = 500 if full else 50
        self.log_view.delete("1.0", tk.END)
        self.log_view.insert(tk.END, f"\u6b63\u5728\u83b7\u53d6\u6700\u540e {tail} \u884c...\n")

        ps_content = f"""$remote = "{ip}"
Invoke-Command -ComputerName $remote -ScriptBlock {{
    Get-Content "C:\\Users\\Administrator\\Desktop\\minimax_output.txt" -Tail {tail} -ErrorAction SilentlyContinue
}}
"""
        tmp = os.path.join(tempfile.gettempdir(), "logs_minimax_temp.ps1")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(ps_content)

        def _done(output):
            try:
                os.remove(tmp)
            except OSError:
                pass
            self.log_view.delete("1.0", tk.END)
            self.log_view.insert(tk.END, output)
            self.log_view.see(tk.END)

        self._run_ps_file(tmp, _done, timeout=30)

    def _on_clear_logs(self):
        """Clear the log viewer."""
        self.log_view.delete("1.0", tk.END)


def main():
    root = tk.Tk()
    if os.name == "nt":
        try:
            root.iconbitmap(default="")
        except tk.TclError:
            pass
    app = MiniMaxPanel(root)
    root.mainloop()


if __name__ == "__main__":
    main()
