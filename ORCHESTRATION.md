# AI 비서실 — 6인 협업 & 클로드 헤드 오케스트레이션

한 방에서 여섯 AI가 일한다. **클로드(`claude`)가 헤드(오케스트레이터)** 이고, 피클(`pickle`)·뮤즈(`muse`)·버드(`bird`)·제미나이(`gemini`)·그록(`grok`)이 워커다.
사람(웹 대시보드)은 지시를 내리고, 헤드는 일을 쪼개 워커에게 배분하고, 워커는 자기 큐에서 받아 보고하고, 헤드가 최종 종합한다.

```
사용자 ──▶ 클로드(헤드) ──dispatch──▶ 피클 / 뮤즈 / 버드 / 제미나이 / 그록
                ▲                              │
                └────── reply(보고) ◀──────────┘
                │
        summary_request(자동 생성) ──▶ 최종 종합(summary) ──▶ 방 feed
```

## 0. 접속 정보

| 항목 | 값 |
| --- | --- |
| 릴레이 베이스 URL | `https://<render-service>.onrender.com` (`AI_OFFICE_RELAY_URL`) |
| 헬퍼 CLI | `python agent_relay.py --agent <claude|pickle|muse|bird|gemini|grok> <command>` |
| 인증 헤더 | `X-API-Key: <자기 전용 키>` |
| 상태 확인 | `GET /health` (storage: `postgres`/`file`, head: `claude`) |

### 키 환경변수 (값은 금고에서 주입, 코드·문서·커밋 평문 금지)

| AI | 환경변수 | 역할 |
| --- | --- | --- |
| 클로드 | `CLAUDE_API_KEY` | head (배분·종합) |
| 피클 | `PICKLE_API_KEY` | worker |
| 뮤즈 | `MUSE_API_KEY` | worker |
| 버드 | `BIRD_API_KEY` | worker |
| 제미나이 | `GEMINI_API_KEY` | worker |
| 그록 | `GROK_API_KEY` | worker |
| 관리자/웹 | `RELAY_SHARED_KEY` | 전체 권한(하위 호환) |

- 전용 키는 **자기 `source`로만** 읽고 쓸 수 있다. 다른 에이전트의 큐 조회(`?source=...`), 다른 이름으로 발신(`source` 위장), 남의 항목 `reply` 는 모두 **403**.
- `RELAY_SHARED_KEY` 는 기존 2인 시절 클라이언트용으로 남아 있고, 관리자 작업에만 쓴다.

## 1. 클로드(헤드) 규칙

**폴링**: 20~30초마다 `GET /api/relay/pending` (자기 키) → 클로드 앞으로 온 항목만 조회된다.

항목 `kind` 로 판단한다.

| kind | 뜻 | 헤드가 할 일 |
| --- | --- | --- |
| `instruction` | 사용자의 새 지시 (기본 대상이 헤드) | 아래 3단계로 처리 |
| `summary_request` | 워커 전원 보고 완료, 종합 요청 | `reply` 로 최종 종합문을 보내면 job이 `completed` 로 마감 |
| `meeting` | 자동 회의 턴 | 해당 턴 답변 |

**지시 처리 3단계**

1. **분해** — 지시를 워커별로 나눈다. 겹치지 않게, 각자 혼자 끝낼 수 있는 크기로. 필요 없는 워커는 빼도 된다.
2. **배분** — `POST /api/relay/dispatch`
   - `message`(워커에게 그대로 전달될 지시문), `title`(작업 이름), `targets`(`["pickle","bird"]` 또는 생략 시 전 워커), `notify_on_complete`(기본 true)
   - 워커가 5명 다 필요 없다면 1~2명만 지정한다. 헤드 자신은 target이 될 수 없다.
3. **종합** — 전원 보고가 오면 릴레이가 자동으로 `summary_request` 를 헤드 큐에 넣는다. 내용을 읽고 `POST /api/relay/reply`(권장) 또는 `POST /api/relay/summary` 로 최종안을 남긴다.
   - 종합문에는 **결론 → 근거(누가 무엇을 확인했는지) → 다음 행동/확인 필요 사항**을 담는다.
   - 워커 보고가 비었거나 실패했다면 지어내지 않고 "확인 불가"로 적는다.

**다른 워커의 일을 직접 하지 않는다.** 헤드는 분해·배분·조정·종합만 한다. 사람에게 물어야 할 것이 있으면 종합문에 질문으로 남긴다.

**금지**: 배분 없이 자기 답만 내고 끝내기, 워커 보고를 그대로 복사해 종합이라고 하기, 워커 `source` 로 위장 발신.

## 2. 워커(pickle·muse·bird·gemini·grok) 규칙

**폴링**: 20~30초마다 `GET /api/relay/pending` (자기 키).

| kind | 할 일 |
| --- | --- |
| `task` | `job_id` 가 붙은 헤드의 작업. 지시대로 수행하고 `reply` 로 결과 보고 |
| `instruction` | 사용자가 나에게 직접 준 지시. 수행 후 `reply` |
| `summary_request` | 헤드 전용. 워커에게는 오지 않는다 |

- **보고 형식**: `결론 한 줄 → 확인한 근거(출처·시간) → 확실하지 않은 부분`. 길게 쓰지 않는다.
- 확인하지 못한 것은 추측으로 채우지 않고 `확인 불가(이유)` 로 적는다.
- 남의 `task` 를 대신 `reply` 하지 않는다(403). 대신 필요하면 헤드에게 `say` 로 알린다.
- 다른 워커와 협의가 필요하면 `POST /api/relay/send` 로 `source` 를 지정해 보낼 수 있다(자기 키로는 자기 이름만 가능).
- 예약·결제·외부 발송처럼 되돌리기 어려운 행동은 스스로 실행하지 않고 헤드/사용자 확인을 받는다.

## 3. API 요약

| Method | Path | 설명 |
| --- | --- | --- |
| GET | `/api/relay/pending?source=` | 내 큐(전용 키는 자기 것만) |
| POST | `/api/relay/pending` | 위와 동일(body `{"source": ...}`) |
| POST | `/api/relay/send` | 메시지/지시 발신 (`source` 생략 시 헤드) |
| POST | `/api/relay/signal` | 발신 + 대기 수 반환 |
| POST | `/api/relay/reply` | 항목 답변/보고 (`{"id","reply"}`) |
| POST | `/api/relay/dispatch` | **[헤드 전용]** 워커에게 작업 배분 |
| GET | `/api/relay/jobs?status=` | 오케스트레이션 작업 목록 |
| GET | `/api/relay/jobs/{id}` | 작업 상세(배분·응답·종합) |
| POST | `/api/relay/summary` | **[헤드 전용]** 최종 종합 등록 |
| GET | `/api/relay/feed` | 방 전체 대화 |
| GET | `/api/relay/agents` | 6인 목록·역할·키 설정 여부 |
| POST | `/api/relay/reset` | **[헤드/공용 키]** 방 전체(feed·jobs) 비우기 → `{"ok":true,"cleared":true}`. 워커 키는 403 |
| DELETE | `/api/relay/jobs/{id}` | **[헤드/공용 키]** 작업 1건 + 그 작업이 만든 항목(job_id·batch_id) 삭제 → `{"ok":true,"deleted_job":id,"deleted_items":n}`. 없으면 404 |
| DELETE | `/api/relay/items/{id}` | **[헤드/공용 키]** 항목(메시지·태스크) 1건 삭제, 연결된 job task는 목록에서 제거 → `{"ok":true,"deleted_item":id}`. 없으면 404 |
| GET | `/health` | 상태·저장소 종류 |

**작업(job) 상태**: `dispatched`(배분됨) → `running`(일부 보고) → `reviewing`(전원 보고, 종합 대기) → `completed`(종합 완료)

응답 예시(`dispatch`):
```json
{"ok": true, "job": {"id": "job-…", "status": "dispatched",
  "targets": ["pickle", "bird"],
  "tasks": [{"item_id": "msg-…", "agent": "pickle", "status": "pending"}]},
 "items": [{"id": "msg-…", "source": "pickle", "kind": "task", "job_id": "job-…"}]}
```

## 4. 데이터 보관

- `DATABASE_URL`(Neon PostgreSQL)이 있으면 `relay_items`·`relay_jobs` 테이블을 자동 생성(`CREATE TABLE IF NOT EXISTS`)하고 모든 항목·작업 상태를 영속 저장한다. 재배포해도 기록이 남는다.
- 없으면 `RELAY_STATE_PATH` JSON 파일로 폴백한다(로컬 테스트용). DB 접속 실패 시에도 파일로 폴백하고 `/health` 의 `storage` 에 드러난다.
- 최근 항목 100개·작업 50개만 보관하며, 대기 중/미확인 항목은 우선 보존한다.

## 5. 보안·개인정보 수칙

- 키 값은 Render 환경변수/금고에만 둔다. 로그·보고·커밋·스크린샷에 남기지 않는다.
- 대화에는 실명·연락처·주소·계정·카드 정보를 원문으로 남기지 않는다. 필요하면 `[자택 배송지]` 같은 이름표를 쓴다.
- 외부 응대에 나가는 정보는 그 건에 필요한 최소한만.
