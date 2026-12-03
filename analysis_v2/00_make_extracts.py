"""원본 parquet(735MB)에서 분석용 경량 추출본을 만든다. (프로젝트 폴더에서 실행)
 - data/ratings_slim.parquet : 음식점 ko/en 리뷰 전체의 평점·언어·가게·작성자(익명 코드)·연도  (텍스트 없음)
 - data/text_ko.parquet      : 한국어 리뷰 전체 (원문 + 구글 번역문)
 - data/text_en_sample.parquet : 영어 리뷰 표본 (한국어 리뷰가 있는 가게 50만 + 그 외 가게 40만, seed 고정)
"""
import duckdb
c=duckdb.connect(); c.execute("set memory_limit='1500MB'; set temp_directory='/tmp/duck'; select setseed(0.42)")
SRC="reviews_final_th03.parquet"; M="read_csv_auto('place_stats_th03.csv')"
c.execute(f"""create temp table base as
 select r.gmap_id, md5(user_id) uid, rating::tinyint rating, lang_group lang, year(to_timestamp(time/1000))::smallint yr,
        length(text_orig)::int len, m.primary_category cat, text, text_orig, has_translation
 from '{SRC}' r join {M} m using(gmap_id)
 where is_restaurant and lang_group in('ko','en') and rating is not null""")
c.execute("copy (select gmap_id,uid,rating,lang,yr,len,cat from base) to 'analysis_v2/data/ratings_slim.parquet' (format parquet, compression zstd)")
c.execute(r"""copy (select gmap_id,uid,rating,yr,cat,text_orig text_ko,
   case when has_translation then trim(regexp_extract(text, '\(Translated by Google\)\s*(.*?)\s*\(Original\)', 1, 's')) end text_tr
   from base where lang='ko') to 'analysis_v2/data/text_ko.parquet' (format parquet, compression zstd)""")
c.execute("create temp table kp as select distinct gmap_id from base where lang='ko'")
c.execute("""copy (
  (select gmap_id,uid,rating,yr,cat,text_orig text_en, true in_ko_place from base where lang='en' and gmap_id in (select gmap_id from kp) order by random() limit 500000)
  union all
  (select gmap_id,uid,rating,yr,cat,text_orig text_en, false in_ko_place from base where lang='en' and gmap_id not in (select gmap_id from kp) order by random() limit 400000)
 ) to 'analysis_v2/data/text_en_sample.parquet' (format parquet, compression zstd)""")
print(c.sql("select lang,count(*) from base group by 1").fetchall())
print(c.sql("select count(*), count(text_tr), sum((length(text_tr)>0)::int) from 'analysis_v2/data/text_ko.parquet'").fetchall())
print(c.sql("select in_ko_place,count(*) from 'analysis_v2/data/text_en_sample.parquet' group by 1").fetchall())
print(c.sql("select text_ko,text_tr from 'analysis_v2/data/text_ko.parquet' limit 2").fetchall())
