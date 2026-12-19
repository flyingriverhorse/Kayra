import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.config import get_settings
from backend.database.models import DataSource, EDAReport
from backend.main import app


@pytest.fixture
def database_url(tmp_path, monkeypatch):
    """Keep the request and its seed data in the same disposable database."""
    url = f"sqlite+aiosqlite:///{(tmp_path / 'eda.db').as_posix()}"
    monkeypatch.setattr(get_settings(), "DATABASE_URL", url)
    return url


@pytest.fixture
async def db_session(database_url):
    """Close the test connection before pytest cleans up its temporary directory."""
    engine = create_async_engine(database_url)
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            yield session
    finally:
        await engine.dispose()


@pytest.fixture
def client(database_url):
    """Start the application after configuring the isolated database."""
    with TestClient(app, base_url="http://localhost") as c:
        yield c


@pytest.mark.asyncio
async def test_trigger_analysis_creates_report(client, db_session, tmp_path):
    """A submitted analysis creates a report attached to its input dataset."""
    unique_id = str(uuid.uuid4())
    file_path = tmp_path / "input.csv"
    file_path.write_text("col1,col2\n1,2\n3,4", encoding="utf-8")

    ds = DataSource(
        name="Test Dataset",
        type="csv",
        source_id=unique_id,
        test_status="untested",
        config={
            "format": "csv",
            "size_bytes": 100,
            "rows": 10,
            "columns": 2,
            "file_path": str(file_path),
        },
    )
    db_session.add(ds)
    await db_session.commit()
    await db_session.refresh(ds)

    # 2. Trigger analysis
    # TestClient is sync, so we don't await it
    response = client.post(f"/api/eda/{ds.id}/analyze")

    # 3. Verify response
    print(f"Response: {response.status_code} - {response.text}")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "PENDING"
    job_id = data["job_id"]

    # 4. Verify DB entry
    report = await db_session.get(EDAReport, job_id)
    assert report is not None
    assert report.data_source_id == ds.id
    if report.status == "FAILED":
        print(f"Report Failed: {report.error_message}")

    # It might be PENDING, RUNNING or COMPLETED depending on speed
    assert report.status in ["PENDING", "RUNNING", "COMPLETED"]
    assert report.config == {}
    assert report.is_active is True
    assert report.test_status == "untested"
