"""Déploiement du pipeline ML avec Prefect."""

from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import all_flow

if __name__ == "__main__":
    all_flow.serve(
        name="ml-pipeline-all",
        schedules=[
            CronSchedule(
                cron="0 8 * * *",
                timezone="Africa/Tunis",
            )
        ],
        description="Execution quotidienne du pipeline ML",
    )
