"""基于 pydantic-ai 的 L3 原子命题（Atomic Propositions）与一手技术锚点抽取 Agent。"""

import hashlib

from pydantic_ai import Agent
from pydantic_ai.models import Model

from src.agents.prompts.template import PromptTemplateManager
from src.clients.primary_source_client import PrimarySourceClient
from src.contracts.domains.document import AtomicProposition, DocumentEnvelope, Provenance
from src.contracts.enums.pipeline import EpistemicStatus
from src.contracts.schemas.agent_outputs import PropositionExtractionOutput


class PropositionExtractorAgent:
    """将通过筛选的文章拆解为自包含、带溯源与双时态的原子命题。"""

    _SYSTEM_PROMPT_NAME: str = "proposition_system"
    _USER_PROMPT_NAME: str = "proposition_user"

    def __init__(self, model: Model, primary_source_client: PrimarySourceClient) -> None:
        self._primary_source_client = primary_source_client
        self._agent: Agent[None, PropositionExtractionOutput] = Agent(
            model=model,
            output_type=PropositionExtractionOutput,
            instructions=PromptTemplateManager.apply_prompt_template(self._SYSTEM_PROMPT_NAME),
            name="proposition_extractor_agent",
        )

    def _make_prop_id(self, doc_id: str, topic: str, statement: str) -> str:
        digest = hashlib.sha256(f"{doc_id}|{topic}|{statement}".encode()).hexdigest()[:12]
        return f"p-{digest}"

    def extract(
        self,
        doc: DocumentEnvelope,
        body_markdown: str,
        existing_topics: list[str] | None = None,
    ) -> tuple[list[AtomicProposition], int]:
        """抽取原子命题并附加确定性一手锚点，返回 (propositions, total_tokens)。"""
        anchors = self._primary_source_client.extract_anchors(body_markdown)
        existing_topics_block = "\n".join(f"- {t}" for t in existing_topics[:50]) if existing_topics else ""
        user_prompt = PromptTemplateManager.apply_prompt_template(
            self._USER_PROMPT_NAME,
            title=doc.title,
            published_at=doc.published_at.isoformat(),
            existing_topics_block=existing_topics_block,
            body_markdown=body_markdown[:8000],
        )
        result = self._agent.run_sync(user_prompt)

        propositions: list[AtomicProposition] = []
        for item in result.output.propositions:
            topic = item.topic.strip()
            statement = item.statement.strip()
            if not topic or not statement:
                continue
            propositions.append(
                AtomicProposition(
                    prop_id=self._make_prop_id(doc.doc_id, topic, statement),
                    topic=topic,
                    statement=statement,
                    provenance=Provenance(
                        doc_id=doc.doc_id,
                        source_url=doc.canonical_url,
                        source_name=doc.source_name,
                        quote=item.quote.strip(),
                        published_at=doc.published_at,
                    ),
                    published_at=doc.published_at,
                    ingested_at=doc.ingested_at,
                    epistemic_status=EpistemicStatus.SEEDLING,
                    primary_anchors=anchors,
                )
            )
        return propositions, result.usage.total_tokens
