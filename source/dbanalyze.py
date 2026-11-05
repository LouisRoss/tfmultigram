import os
import shutil
import sys
import pathlib
import duckdb

CSV_SOURCE_FOLDER = '/record/multigram/internal'
CSV_FOLDER = 'internal_data'
DB_FILE = 'multigram_internal.duckdb'

def GetNewRawData(internal_number) -> bool:
    shutil.rmtree(CSV_FOLDER, ignore_errors=True)
    source_path = f'{CSV_SOURCE_FOLDER}{internal_number}'
    if not os.path.exists(source_path):
        print(f'No data found for internal number {internal_number}.')
        return False

    shutil.copytree(source_path, CSV_FOLDER)
    return True

def InitializeDuckDB(con):
    internal_data_path = pathlib.Path(CSV_FOLDER)
    if not internal_data_path.exists():
        print(f'Internal data folder does not exist: {CSV_FOLDER}')
        return
    synaptic_files = [file for file in internal_data_path.glob('*_synaptic_contribution.csv') if file.is_file()]

    for distance in range(1, len(synaptic_files) + 1):
        csv_file = CSV_FOLDER + f'/{distance}_synaptic_contribution.csv'
        internal_csv_path = pathlib.Path(csv_file)
        if not internal_csv_path.exists():
            print(f'CSV file for distance {distance} does not exist: {csv_file}')
            continue
        synaptic_table_name = f'synaptic_contribution_{distance}'
        con.execute(f"""
            CREATE TABLE IF NOT EXISTS {synaptic_table_name} AS
            SELECT *
            FROM read_csv_auto('{csv_file}', HEADER=true, AUTO_DETECT=true)
        """)
        print(f'Created table {synaptic_table_name} from {csv_file}')


def Run(internal_number):
    if internal_number >= 0:
        db_path = pathlib.Path(DB_FILE)
        if db_path.exists():
            print(f'Deleting existing database file: {DB_FILE}')
            db_path.unlink()  # This will remove the file

    con = duckdb.connect(DB_FILE)

    if internal_number >= 0:
        if not GetNewRawData(internal_number):
            return

        InitializeDuckDB(con)

    columns = con.execute("""
        SELECT column_name 
        FROM information_schema.columns 
        WHERE table_name = 'synaptic_contribution_1' 
        AND data_type IN ('BIGINT', 'INTEGER', 'DOUBLE', 'FLOAT')
    """).fetchall()
    print(f'Fetched {len(columns)} columns from synaptic_contribution_1 table.')
    #column_names = [col[0] for col in columns if not col[0].isnumeric() and col[0] not in ('.', ',', '?', '>>>', '"', "'", '(', ')', '[', ']', '{', '}', '-', '_', '=', '+', '*', '/', '\\', '|', ':', ';', '<', '>', '!', '@', '#', '$', '%', '^', '&', 'in', 'to', 'at', 'with', 'on', 'and', 'not', 
    #                                                                                       'for', 'of', 'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'shall', 'should', 'can', 'could', 'may', 'might', 'must', 'both', 'when', 'freeze', 'like', 'full')]

    column_names = [col[0] for col in columns]
    #print(f'Column names: {column_names}')
    #column_names = ['once']

    # 2. Build a query to check which ones have a non-zero sum
    sum_checks = ", ".join([f"SUM({c}) AS {c}" for c in column_names])
    print(f'Sum checks query: {sum_checks}')
    #print(f'SELECT SUM({column_names[2]}) AS {column_names[2]} FROM synaptic_contribution_1')
    #sums_result = con.execute(f'SELECT SUM({column_names[2]}) AS start_of_seq FROM synaptic_contribution_1').fetchone()
    #sums_result = con.execute(f"SELECT SUM(once) as once FROM synaptic_contribution_1").fetchone()
    sums_result = con.execute(f"SELECT {sum_checks} FROM synaptic_contribution_1").fetchone()
    print(f'Sums: {sums_result[0]}')
    #sums_result = con.execute(f"SELECT SUM(once) as once, SUM(upon) as upon, SUM(time) as time FROM synaptic_contribution_1").fetchall()

    # 3. Keep only columns where the sum is not zero
    active_columns = [
        name for name, total in zip(column_names, sums_result) if total != 0
    ]
    print(f'Active columns with non-zero sum: {active_columns}')

    # 4. Query your final data with just the active columns
    final_query = f"SELECT token, {', '.join(active_columns)} FROM synaptic_contribution_1 WHERE distance = 1 AND once > 0"
    df = con.execute(final_query).df()
    print(df)

    # Example query to fetch data from the synaptic_contribution table
    result = con.execute('SELECT * FROM synaptic_contribution_1').fetchall()
    print(f'Fetched {len(result)} rows from synaptic_contribution_1 table.')

    result = con.execute('SELECT token, once FROM synaptic_contribution_1 WHERE distance = 1 AND once > 0').fetchall()
    for row in result:
        print(f'Token: {row[0]}, Once: {row[1]}')

    result = con.execute('SELECT SUM(upon) FROM synaptic_contribution_1 WHERE distance = 2').fetchall()
    print(f'Sum of "upon" for distance = 2: {result[0][0]}')

    # Close the connection
    con.close()

# Execution starts here.
if __name__ == "__main__":
    internal_number = -1
    if len(sys.argv) > 1:
        internal_number = int(sys.argv[1])

    Run(internal_number)
