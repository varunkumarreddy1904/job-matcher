import asyncio
from unittest.mock import AsyncMock, patch
from app.workers.retrain_trigger import start_retrain_trigger
from app.config import settings

async def test_poller_skips_when_below_threshold():
    with patch("app.workers.retrain_trigger.count_unconsumed_recruiter", new_callable=AsyncMock) as mock_count:
        with patch("app.workers.retrain_trigger.run_training", new_callable=AsyncMock) as mock_train:
            mock_count.return_value = settings.retrain_threshold_n - 1
            
            # Start worker but stop after one loop
            with patch("asyncio.sleep", side_effect=[None, asyncio.CancelledError]):
                try:
                    await start_retrain_trigger()
                except asyncio.CancelledError:
                    pass
            
            mock_count.assert_called()
            mock_train.assert_not_called()

async def test_poller_triggers_when_at_threshold():
    with patch("app.workers.retrain_trigger.count_unconsumed_recruiter", new_callable=AsyncMock) as mock_count:
        with patch("app.workers.retrain_trigger.run_training", new_callable=AsyncMock) as mock_train:
            mock_count.return_value = settings.retrain_threshold_n
            mock_train.return_value = {"status": "success"}
            
            with patch("asyncio.sleep", side_effect=[None, asyncio.CancelledError]):
                try:
                    await start_retrain_trigger()
                except asyncio.CancelledError:
                    pass
            
            mock_count.assert_called()
            mock_train.assert_called()

async def test_poller_resilient_to_training_errors():
    with patch("app.workers.retrain_trigger.count_unconsumed_recruiter", new_callable=AsyncMock) as mock_count:
        with patch("app.workers.retrain_trigger.run_training", side_effect=Exception("Training failed")):
            mock_count.return_value = settings.retrain_threshold_n
            
            with patch("asyncio.sleep", side_effect=[None, asyncio.CancelledError]):
                try:
                    await start_retrain_trigger()
                except asyncio.CancelledError:
                    pass
            
            mock_count.assert_called()
            # Worker should continue despite error (verified by fact it didn't raise before CancelledError)
