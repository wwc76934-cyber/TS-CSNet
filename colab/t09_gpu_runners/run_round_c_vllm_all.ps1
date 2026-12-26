# Bulletproof Sliced vLLM Orchestrator for TS-T09 Round-C (All 3 Full-1,494 DEV Passes on T4!)
# Pass C1: Qwen/Qwen3-8B-AWQ (awq, half) R5_HYBRID      -> winner_full_dev_r5.jsonl   (M8 Winner)
# Pass C2: Qwen/Qwen3-8B-AWQ (awq, half) R0_NONE        -> winner_full_dev_r0.jsonl   (M7 Exact Same-Model Single-Doc!)
# Pass C3: Qwen/Qwen3-4B-Instruct-2507 (fp16) R5_HYBRID -> qwen3_4b_full_dev_r5.jsonl (Q3 Size Ablation!)
# Hard CU floor guard: skips optional passes if balance < 49.0 CU (hard cap floor = 43.35 CU), and ALWAYS stops GPU at exit!

$ErrorActionPreference = "Continue"
$COLAB = "C:\Users\18137\.local\bin\colab.exe"
$LocalOut = "data\text_t09\colab_imported\llm_round_c"
New-Item -ItemType Directory -Force -Path $LocalOut | Out-Null

function Get-ColabBalance {
    $txt = (& $COLAB usage 2>&1 | Out-String)
    Write-Host $txt.Trim()
    if ($txt -match "Current balance:\s*([0-9\.]+)") {
        return [double]$Matches[1]
    }
    return -1.0
}

function Run-VllmPass {
    param(
        [string]$PassName,
        [string]$ModelId,
        [string]$Quant,
        [string]$HistoryMode,
        [string]$OutFileName,
        [string]$Tag,
        [int]$MaxNewTokens = 544
    )
    $slices = @(
        @(0, 375),
        @(375, 750),
        @(750, 1125),
        @(1125, 1494)
    )
    $remoteOut = "/content/t09_out/llm_round_c/$OutFileName"
    $remoteMan = $remoteOut -replace "\.jsonl$", ".manifest.json"
    $localFile = Join-Path $LocalOut $OutFileName
    $localMan  = Join-Path $LocalOut ($OutFileName -replace "\.jsonl$", ".manifest.json")
    $cfgLocal  = Join-Path $env:TEMP "t09_vllm_slice.json"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)

    Write-Host "`n================ START PASS $PassName ($ModelId | $HistoryMode) ================"
    foreach ($sl in $slices) {
        $s0 = $sl[0]; $s1 = $sl[1]
        $cfgObj = @{
            model_id       = $ModelId
            quantization   = $Quant
            input_jsonl    = "/content/t09_work/upload/t09_full_dev_risk_llm_input.jsonl"
            output_jsonl   = $remoteOut
            history_mode   = $HistoryMode
            tag            = "${Tag}_${s0}_${s1}"
            start_idx      = $s0
            end_idx        = $s1
            max_new_tokens = $MaxNewTokens
            chunk_size     = 190
        }
        $jsonStr = ($cfgObj | ConvertTo-Json -Depth 4)
        [System.IO.File]::WriteAllText($cfgLocal, $jsonStr, $utf8NoBom)

        $ok = $false
        for ($attempt = 1; $attempt -le 2; $attempt++) {
            Write-Host "[$PassName] Slice [${s0}:${s1}] attempt $attempt ..."
            & $COLAB upload $cfgLocal /content/t09_vllm_slice.json | Out-Host
            $outExec = (& $COLAB exec --timeout 3300 -f colab\t09_gpu_runners\exec_vllm_slice.py 2>&1 | Out-String)
            Write-Host $outExec.Trim()
            if ($LASTEXITCODE -eq 0 -and ($outExec -match "SLICE_FINISH rc=0")) {
                $ok = $true
                break
            }
            Write-Host "[$PassName] Slice [${s0}:${s1}] attempt $attempt did not hit SLICE_FINISH rc=0; retrying cleanly..."
            Start-Sleep -Seconds 5
        }
        # Always pull latest checkpoint locally after every slice!
        & $COLAB download $remoteOut $localFile | Out-Host
        & $COLAB download $remoteMan $localMan | Out-Host
        if (Test-Path $localFile) {
            $cnt = (Get-Content $localFile | Measure-Object -Line).Lines
            Write-Host "[$PassName] Local checkpoint synced: $localFile ($cnt lines)"
        }
        if (-not $ok) {
            Write-Host "[$PassName] WARNING: Slice [${s0}:${s1}] failed after 2 attempts."
            break
        }
    }
    $bal = Get-ColabBalance
    Write-Host "================ END PASS $PassName | Balance=$bal CU ================"
    return $bal
}

# Provision fresh T4, upload DEV bundle & upgraded vLLM runner
Write-Host "[BOOT] Provisioning fresh T4 session..."
& $COLAB new --gpu T4 | Out-Host
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Failed to provision T4!"
    exit 1
}
& $COLAB upload data\text_t09\t09_colab_bundle_v2.tar.gz /content/t09_colab_bundle_v2.tar.gz | Out-Host
& $COLAB upload colab\t09_gpu_runners\run_vllm_t09.py /content/run_vllm_t09.py | Out-Host
$b0 = Get-ColabBalance

# Pass C1: Qwen3-8B-AWQ R5_HYBRID (ALL 1,494 DEV PDFs -> M8 Winner!)
$b1 = Run-VllmPass -PassName "C1_8B_AWQ_R5" -ModelId "Qwen/Qwen3-8B-AWQ" -Quant "awq" `
    -HistoryMode "R5_HYBRID" -OutFileName "winner_full_dev_r5.jsonl" -Tag "Qwen3_8B_AWQ_FullDEV_R5" -MaxNewTokens 544

# Pass C2: Qwen3-8B-AWQ R0_NONE (ALL 1,494 DEV PDFs -> M7 Exact Same-Model Single-Doc!)
if ($b1 -lt 0 -or $b1 -ge 49.0) {
    $b2 = Run-VllmPass -PassName "C2_8B_AWQ_R0" -ModelId "Qwen/Qwen3-8B-AWQ" -Quant "awq" `
        -HistoryMode "R0_NONE" -OutFileName "winner_full_dev_r0.jsonl" -Tag "Qwen3_8B_AWQ_FullDEV_R0" -MaxNewTokens 544
} else {
    Write-Host "BUDGET_GUARD: Skipping C2 (balance=$b1 < 49.0)"
    $b2 = $b1
}

# Pass C3: Qwen3-4B-Instruct-2507 (native fp16) R5_HYBRID (ALL 1,494 DEV PDFs -> Q3 Same-Retrieval Size Ablation!)
if ($b2 -lt 0 -or $b2 -ge 49.0) {
    $b3 = Run-VllmPass -PassName "C3_4B_FP16_R5" -ModelId "Qwen/Qwen3-4B-Instruct-2507" -Quant "none" `
        -HistoryMode "R5_HYBRID" -OutFileName "qwen3_4b_full_dev_r5.jsonl" -Tag "Qwen3_4B_FP16_FullDEV_R5" -MaxNewTokens 512
} else {
    Write-Host "BUDGET_GUARD: Skipping C3 (balance=$b2 < 49.0)"
    $b3 = $b2
}

Write-Host "`n[CLEANUP] Stopping ALL Colab GPU sessions immediately..."
& $COLAB stop --all | Out-Host
Start-Sleep -Seconds 3
$bf = Get-ColabBalance
Write-Host "ROUND_C_ALL_DONE FinalBalance=$bf"
