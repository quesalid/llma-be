from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from lib.corpus_storage import CorpusStorage
from lib.models import Pipeline, PipelineCorpusDocument, User
from lib.pipelines import PipelineNotFoundError, PipelineNotOwnedError


async def upload_corpus(
    db: AsyncSession,
    storage: CorpusStorage,
    user: User,
    pipeline_id: str,
    files: list[tuple[str, bytes]],
) -> list[PipelineCorpusDocument]:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    if pipeline_id not in user.ownedPipelines:
        raise PipelineNotOwnedError(pipeline_id)

    documents = []
    for filename, content in files:
        storage_key = await storage.save(pipeline_id, filename, content)
        document = PipelineCorpusDocument(
            id=str(uuid4()),
            pipeline=pipeline_id,
            filename=filename,
            sizeBytes=len(content),
            storageKey=storage_key,
        )
        db.add(document)
        documents.append(document)

    await db.commit()
    for document in documents:
        await db.refresh(document)
    return documents
