# 0.1 · Windows에서 Qwen3.5 4B 실행 확인

## 검증 결과

2026-12-25에 Windows 10 22H2, Ollama 0.40.21, NVIDIA GeForce RTX 4060 Ti 8GB 환경에서 확인했다.

| 항목 | 관찰 결과 |
|---|---|
| 모델 설치 | 기본 서버와 검증용 서버의 `/api/tags`에서 모두 `qwen3.5:4b` 확인. ID `d8b0f5e9760c`, Q4_K_M, 3,324,173,934바이트 |
| 기본 서버 | `127.0.0.1:11434`에서 수신. 시작 로그의 `Ollama cloud disabled: false`로 클라우드 기능이 켜져 있음을 확인 |
| 검증용 서버 | `127.0.0.1:11435`에서 수신. `OLLAMA_NO_CLOUD=1`로 실행해 로그에서 `Ollama cloud disabled: true` 확인 |
| 추론 중 `ollama ps` | 두 번 모두 `SIZE 3.1 GB`, `PROCESSOR 100% GPU`, `CONTEXT 4096`, `RUNNER llamacpp` |
| GPU 적재 | 서버 로그에서 33개 레이어 모두 GPU에 적재됨을 확인. 첫 실행 중 `nvidia-smi`에서 RTX 4060 Ti의 전체 GPU 사용률은 39%로 측정 |
| 응답 완료 | 첫 실행에서 1부터 50까지 순서대로 출력. 아래 절차로 재실행한 요청까지 두 번 모두 `done=true`, `done_reason=stop`, `eval_count=141` |

첫 요청에서 응답이 시작된 뒤 18시 22분 37.708초에 `ollama ps` 조회를 마쳤다. 서버가 마지막 응답을 보낸 시각은 18시 22분 39.609초였다(한국 시간). 검증 후 임시 서버를 종료했다. 기본 서버의 클라우드 기능은 계속 켜져 있다.

## 모델 준비

Windows용 Ollama를 실행한 뒤 PowerShell 7에서 기본 서버와 모델 목록을 확인한다.

```powershell
ollama --version
(Invoke-RestMethod 'http://127.0.0.1:11434/api/tags').models | Select-Object name, size
```

목록에 `qwen3.5:4b`가 없으면 인터넷에 연결한 상태에서 `ollama pull qwen3.5:4b`를 실행한다. 이 PC에서는 Ollama가 모델을 `%USERPROFILE%\.ollama\models`에 저장한다.

## 로컬 전용 서버에서 추론 재현

**첫 번째 PowerShell 창**에서 검증용 서버를 실행한다. 기본 앱과 함께 실행할 수 있도록 별도 포트 11435를 사용한다. 환경 변수는 이 창과 여기서 실행하는 프로세스에만 적용된다.

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11435'
$env:OLLAMA_NO_CLOUD = '1'
ollama serve
```

시작 로그에서 `Ollama cloud disabled: true`와 `Listening on 127.0.0.1:11435`를 확인한다. [Ollama 로컬 전용 설정](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features)

**두 번째 PowerShell 7 창**에서 같은 서버의 모델 목록을 조회하고 숫자 나열을 요청한다. 첫 번째 내용이 도착하면 `ollama ps`를 실행한다.

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11435'
$api = "http://$env:OLLAMA_HOST/api"
(Invoke-RestMethod "$api/tags").models | Where-Object name -eq 'qwen3.5:4b' | Format-List name, size, digest

$body = @{
    model = 'qwen3.5:4b'
    messages = @(@{ role = 'user'; content = '1부터 50까지의 숫자를 쉼표로 구분해서 적어 줘. 숫자만 출력해.' })
    stream = $true
    think = $false
    options = @{ num_ctx = 4096; num_predict = 256; temperature = 0 }
} | ConvertTo-Json -Depth 5

$sampled = $false
$body | curl.exe -sS -N "$api/chat" -H 'Content-Type: application/json' --data-binary '@-' |
    ForEach-Object {
        $part = $_ | ConvertFrom-Json
        if ($part.error) { throw $part.error }
        if (!$sampled -and !$part.done -and !([string]::IsNullOrWhiteSpace($part.message.content))) {
            ollama ps
            $sampled = $true
        }
        if ($part.done) { $part | Format-List done, done_reason, eval_count }
    }
```

모델 목록과 `ollama ps`에 모두 `qwen3.5:4b`가 표시되고, 마지막 응답의 `done`이 `True`이며 `eval_count`가 양수인지 확인한다. `PROCESSOR`는 모델이 적재된 위치를, `CONTEXT`는 이번 실행의 컨텍스트 길이를 나타낸다. [Ollama GPU 적재 확인](https://docs.ollama.com/faq#how-can-i-tell-if-my-model-was-loaded-onto-the-gpu)

검증을 마치면 두 번째 창에서 `ollama stop qwen3.5:4b`를 실행하고 첫 번째 창에서 Ctrl+C로 서버를 종료한다. 두 창을 닫으면 임시 환경 설정도 끝난다.
