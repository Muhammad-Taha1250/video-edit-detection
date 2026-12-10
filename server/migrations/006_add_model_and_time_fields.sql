-- ============================================
-- Migration 006: Add created_at to videos, model_set and training_data_description to analysis_results
-- Safe to run multiple times without data loss
-- ============================================

USE video_edit_detection;

DROP PROCEDURE IF EXISTS AddColumnIfNotExists;
DELIMITER $$
CREATE PROCEDURE AddColumnIfNotExists(
    IN dbName VARCHAR(64),
    IN tableName VARCHAR(64),
    IN colName VARCHAR(64),
    IN colDef TEXT
)
BEGIN
    IF NOT EXISTS (
        SELECT * FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = dbName
          AND TABLE_NAME = tableName
          AND COLUMN_NAME = colName
    ) THEN
        SET @sql = CONCAT('ALTER TABLE `', dbName, '`.`', tableName, '` ADD COLUMN `', colName, '` ', colDef);
        PREPARE stmt FROM @sql;
        EXECUTE stmt;
        DEALLOCATE PREPARE stmt;
    END IF;
END$$
DELIMITER ;

CALL AddColumnIfNotExists('video_edit_detection', 'videos', 'created_at', 'DATETIME NULL DEFAULT CURRENT_TIMESTAMP');
CALL AddColumnIfNotExists('video_edit_detection', 'analysis_results', 'model_set', 'VARCHAR(50) NULL DEFAULT NULL');
CALL AddColumnIfNotExists('video_edit_detection', 'analysis_results', 'training_data_description', 'TEXT NULL DEFAULT NULL');

ALTER TABLE analysis_results MODIFY COLUMN model_name VARCHAR(100) NULL DEFAULT 'VideoEditDetect v3';

DROP PROCEDURE IF EXISTS AddColumnIfNotExists;

-- Backfill created_at from upload_date if created_at is null
UPDATE videos SET created_at = upload_date WHERE created_at IS NULL AND upload_date IS NOT NULL;
