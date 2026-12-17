"""IDE 运行入口：默认启动内机提醒中心。

外机需要另开一个终端：python -m app.outdoor
"""

from app.indoor import main

if __name__ == "__main__":
    main()
